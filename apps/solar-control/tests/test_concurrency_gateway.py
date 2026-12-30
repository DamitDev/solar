"""Gateway concurrency admission, lease lifecycle and HTTP 429 mapping (#102)."""

import asyncio
import logging
from contextlib import ExitStack, asynccontextmanager, contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
from httpx import ASGITransport, AsyncClient
from starlette.requests import ClientDisconnect

from app.config import settings
from app.database.api_keys import ApiKey
from app.database.concurrency import ConcurrencyIdeal
from app.gateway import OpenAIGateway
from app.main import app
from app.models import RegistryEntry, WSMessageType
from app.models.virtual_model import VirtualModelContract, VirtualModelResponse
from app.redis_state.concurrency import (
    ANONYMOUS_ACTOR,
    REASON_IDEAL,
    REASON_USER_LIMIT,
    AdmissionResult,
)
from app.routes import openai as openai_routes
from app.services import concurrency_limit, concurrency_policy
from app.services.concurrency_limit import (
    ConcurrencyLease,
    ConcurrencyLimitError,
    acquire_lease,
)
from app.services.concurrency_policy import EffectivePolicy, PolicyUnavailableError

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def _reset_warning_flags(monkeypatch):
    monkeypatch.setattr(concurrency_limit, "_WARNED_ADMISSION_FAILURE", False)
    monkeypatch.setattr(concurrency_limit, "_WARNED_RELEASE_FAILURE", False)
    monkeypatch.setattr(concurrency_policy, "_WARNED_FAILURE", False)
    monkeypatch.setattr(concurrency_policy, "_WARNED_CACHE_WRITE_FAILURE", False)
    monkeypatch.setattr("app.gateway._WARNED_ADMIT_ALIAS_FAILURE", False, raising=False)
    yield


def _ideal_error(alias="core", ideal=8, *, active=None, limit=None, actor=None):
    return ConcurrencyLimitError(
        alias=alias,
        reason=REASON_IDEAL,
        ideal=ideal,
        limit=limit,
        active=ideal if active is None else active,
        actor=actor,
    )


def _user_error(alias="core", limit=2, *, ideal=8, active=2, actor="team-alpha"):
    return ConcurrencyLimitError(
        alias=alias,
        reason=REASON_USER_LIMIT,
        ideal=ideal,
        limit=limit,
        active=active,
        actor=actor,
    )


def _vm(name, targets):
    return VirtualModelResponse(
        id="00000000-0000-0000-0000-000000000001",
        name=name,
        targets=list(targets),
        contract=VirtualModelContract(),
    )


def _registry_entry():
    return RegistryEntry(
        host_id="h1",
        instance_id="i1",
        url="http://up",
        api_key="k",
        model_alias="core",
        context_size=4096,
        capabilities=None,
        supported_endpoints=[
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/classify",
            "/v1/embeddings",
            "/v1/rerank",
            "/v1/audio/transcriptions",
        ],
        backend_type="sglang",
    )


class _ResponseContext:
    def __init__(self, response):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, *_exc):
        return False


class _FakeResponse:
    def __init__(
        self,
        status=200,
        *,
        payload=None,
        body=b"",
        chunks=(),
        hold=None,
        hold_started=None,
    ):
        self.status = status
        self.headers = {"Content-Type": "application/json"}
        self._payload = {} if payload is None else payload
        self._body = body
        self._chunks = list(chunks)
        self._hold = hold
        self._hold_started = hold_started

    async def json(self):
        return self._payload

    async def text(self):
        if isinstance(self._body, bytes):
            return self._body.decode()
        return str(self._body)

    async def read(self):
        return self._body

    @property
    def content(self):
        async def gen():
            for index, chunk in enumerate(self._chunks):
                yield chunk
                if index == 1 and self._hold is not None:
                    if self._hold_started is not None:
                        self._hold_started.set()
                    await self._hold.wait()

        return gen()


@asynccontextmanager
async def _no_routing_context(*_args, **_kwargs):
    yield


@contextmanager
def _gateway_harness(gateway, *, response=None, post_error=None, events=None):
    events = [] if events is None else events
    instance = _registry_entry()
    if post_error is not None:

        def post(*_args, **_kwargs):
            raise post_error

    else:

        def post(*_args, **_kwargs):
            return _ResponseContext(
                response if response is not None else _FakeResponse()
            )

    gateway.session = SimpleNamespace(post=post)
    find = AsyncMock(return_value=instance)

    async def broadcast(self, event, **_kwargs):
        events.append(event["type"])

    with ExitStack() as stack:
        stack.enter_context(patch.object(OpenAIGateway, "_ensure_session", AsyncMock()))
        stack.enter_context(
            patch.object(OpenAIGateway, "_broadcast_routing_event", broadcast)
        )
        stack.enter_context(
            patch.object(
                OpenAIGateway,
                "_resolve_virtual",
                AsyncMock(return_value=(None, None, None)),
            )
        )
        stack.enter_context(
            patch.object(OpenAIGateway, "_find_instance_or_retry", find)
        )
        stack.enter_context(
            patch.object(OpenAIGateway, "_routing_context", _no_routing_context)
        )
        stack.enter_context(
            patch.object(OpenAIGateway, "_fill_usage_gaps", AsyncMock(return_value={}))
        )
        stack.enter_context(patch.object(OpenAIGateway, "_emit_success", AsyncMock()))
        stack.enter_context(patch.object(OpenAIGateway, "_emit_error", AsyncMock()))
        stack.enter_context(
            patch.object(OpenAIGateway, "_schedule_abandoned_request", MagicMock())
        )
        stack.enter_context(
            patch(
                "app.gateway.host_db.get_host",
                AsyncMock(return_value=SimpleNamespace(name="h1")),
            )
        )
        stack.enter_context(patch("app.gateway.health_store.mark_healthy", AsyncMock()))
        stack.enter_context(patch("app.gateway.health_store.mark_failed", AsyncMock()))
        yield SimpleNamespace(events=events, find=find, instance=instance)


class _FakeStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self):
        return None


class TestConcurrencyLimitError:
    def test_is_value_error_for_gateway_error_conventions(self):
        error = _ideal_error()
        assert isinstance(error, ValueError)

    def test_model_ideal_message_and_fields(self):
        error = ConcurrencyLimitError(
            alias="core",
            reason=REASON_IDEAL,
            ideal=8,
            limit=None,
            active=8,
        )
        assert str(error) == (
            "CONCURRENCY: model core is at its ideal load of 8 concurrent requests"
        )
        assert error.alias == "core"
        assert error.reason == REASON_IDEAL
        assert error.ideal == 8
        assert error.limit is None
        assert error.active == 8

    def test_user_limit_message_and_fields(self):
        error = _user_error(actor="team-alpha")
        assert str(error) == (
            "CONCURRENCY: API key 'team-alpha' is at its concurrency limit of 2 "
            "for model core"
        )
        assert error.reason == REASON_USER_LIMIT
        assert error.limit == 2
        assert error.active == 2
        assert error.actor == "team-alpha"

    def test_user_limit_message_without_actor_names_unknown(self):
        error = ConcurrencyLimitError(
            alias="core", reason=REASON_USER_LIMIT, limit=1, actor=None
        )
        assert str(error) == (
            "CONCURRENCY: API key 'unknown' is at its concurrency limit of 1 "
            "for model core"
        )


class TestConcurrencyLease:
    async def test_release_is_idempotent(self):
        store = SimpleNamespace(release=AsyncMock())
        lease = ConcurrencyLease(alias="core", actor="k1", store=store)
        await lease.release()
        await lease.release()
        store.release.assert_awaited_once_with("core", "k1")
        assert lease.released is True

    async def test_inactive_lease_release_is_a_noop(self):
        store = SimpleNamespace(release=AsyncMock())
        lease = ConcurrencyLease(alias="core", actor="k1", store=store, active=False)
        await lease.release()
        store.release.assert_not_awaited()
        assert lease.released is True

    async def test_release_survives_cancellation(self):
        started = asyncio.Event()
        finish = asyncio.Event()
        completed = []

        class _SlowStore:
            async def release(self, alias, actor):
                started.set()
                await finish.wait()
                completed.append((alias, actor))

        lease = ConcurrencyLease(alias="core", actor="k1", store=_SlowStore())
        task = asyncio.create_task(lease.release())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert lease.released is True
        finish.set()
        for _ in range(10):
            await asyncio.sleep(0)
        assert completed == [("core", "k1")]

    async def test_release_failure_warns_once_across_leases(self, caplog):
        caplog.set_level(logging.WARNING, logger="app.services.concurrency_limit")
        first_store = SimpleNamespace(
            release=AsyncMock(side_effect=RuntimeError("redis down"))
        )
        second_store = SimpleNamespace(
            release=AsyncMock(side_effect=RuntimeError("redis down"))
        )
        first = ConcurrencyLease(alias="core", actor="k1", store=first_store)
        second = ConcurrencyLease(alias="wind", actor="k2", store=second_store)
        await first.release()
        await second.release()
        first_store.release.assert_awaited_once_with("core", "k1")
        second_store.release.assert_awaited_once_with("wind", "k2")
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "Failed to release concurrency lease" in warnings[0].getMessage()

    async def test_release_failure_after_cancellation_still_warns(self, caplog):
        caplog.set_level(logging.WARNING, logger="app.services.concurrency_limit")
        started = asyncio.Event()
        finish = asyncio.Event()

        class _SlowFailingStore:
            async def release(self, alias, actor):
                started.set()
                await finish.wait()
                raise RuntimeError("redis down")

        lease = ConcurrencyLease(alias="core", actor="k1", store=_SlowFailingStore())
        task = asyncio.create_task(lease.release())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        finish.set()
        for _ in range(20):
            await asyncio.sleep(0)
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "Failed to release concurrency lease" in warnings[0].getMessage()

    async def test_async_context_manager_releases(self):
        store = SimpleNamespace(release=AsyncMock())
        lease = ConcurrencyLease(alias="core", actor="k1", store=store)
        async with lease as entered:
            assert entered is lease
        store.release.assert_awaited_once_with("core", "k1")


class TestAcquireLease:
    async def test_admit_passes_policy_and_returns_active_lease(self):
        store = SimpleNamespace(
            try_admit=AsyncMock(return_value=AdmissionResult(allowed=True))
        )
        resolve = AsyncMock(return_value=EffectivePolicy(ideal=8, user_limit=2))
        with (
            patch.object(concurrency_limit, "concurrency_store", store),
            patch.object(concurrency_limit, "resolve_policy", resolve),
        ):
            lease = await acquire_lease(
                "core", api_key_id="k1", api_key_name="team-alpha"
            )
        assert lease.alias == "core"
        assert lease.actor == "k1"
        assert lease.active is True
        assert lease.store is store
        resolve.assert_awaited_once_with("k1", "core", raise_on_error=True)
        store.try_admit.assert_awaited_once_with("core", "k1", ideal=8, user_limit=2)

    async def test_anonymous_actor_uses_shared_bucket_and_no_user_limit(self):
        store = SimpleNamespace(
            try_admit=AsyncMock(return_value=AdmissionResult(allowed=True))
        )
        resolve = AsyncMock(return_value=EffectivePolicy(ideal=4, user_limit=None))
        with (
            patch.object(concurrency_limit, "concurrency_store", store),
            patch.object(concurrency_limit, "resolve_policy", resolve),
        ):
            lease = await acquire_lease("core", api_key_id=None, api_key_name=None)
        assert lease.actor == ANONYMOUS_ACTOR
        resolve.assert_awaited_once_with(None, "core", raise_on_error=True)
        store.try_admit.assert_awaited_once_with(
            "core", ANONYMOUS_ACTOR, ideal=4, user_limit=None
        )

    async def test_user_limit_denial_raises_with_policy_and_observed_active(self):
        store = SimpleNamespace(
            try_admit=AsyncMock(
                return_value=AdmissionResult(
                    allowed=False,
                    reason=REASON_USER_LIMIT,
                    model_active=3,
                    user_active=2,
                )
            )
        )
        resolve = AsyncMock(return_value=EffectivePolicy(ideal=8, user_limit=2))
        with (
            patch.object(concurrency_limit, "concurrency_store", store),
            patch.object(concurrency_limit, "resolve_policy", resolve),
            pytest.raises(ConcurrencyLimitError) as raised,
        ):
            await acquire_lease("core", api_key_id="k1", api_key_name="team-alpha")
        error = raised.value
        assert error.reason == REASON_USER_LIMIT
        assert error.alias == "core"
        assert error.ideal == 8
        assert error.limit == 2
        assert error.active == 2
        assert error.actor == "team-alpha"
        assert str(error) == (
            "CONCURRENCY: API key 'team-alpha' is at its concurrency limit of 2 "
            "for model core"
        )

    async def test_user_limit_denial_falls_back_to_key_id_when_name_missing(self):
        store = SimpleNamespace(
            try_admit=AsyncMock(
                return_value=AdmissionResult(
                    allowed=False,
                    reason=REASON_USER_LIMIT,
                    model_active=1,
                    user_active=1,
                )
            )
        )
        resolve = AsyncMock(return_value=EffectivePolicy(ideal=8, user_limit=1))
        with (
            patch.object(concurrency_limit, "concurrency_store", store),
            patch.object(concurrency_limit, "resolve_policy", resolve),
            pytest.raises(ConcurrencyLimitError) as raised,
        ):
            await acquire_lease("core", api_key_id="key-123", api_key_name=None)
        assert raised.value.actor == "key-123"
        assert "API key 'key-123'" in str(raised.value)

    async def test_model_ideal_denial_raises_with_model_message(self):
        store = SimpleNamespace(
            try_admit=AsyncMock(
                return_value=AdmissionResult(
                    allowed=False,
                    reason=REASON_IDEAL,
                    model_active=8,
                    user_active=1,
                )
            )
        )
        resolve = AsyncMock(return_value=EffectivePolicy(ideal=8, user_limit=None))
        with (
            patch.object(concurrency_limit, "concurrency_store", store),
            patch.object(concurrency_limit, "resolve_policy", resolve),
            pytest.raises(ConcurrencyLimitError) as raised,
        ):
            await acquire_lease("core", api_key_id="k1", api_key_name="team-alpha")
        error = raised.value
        assert error.reason == REASON_IDEAL
        assert error.alias == "core"
        assert error.ideal == 8
        assert error.active == 8
        assert error.actor == "team-alpha"
        assert str(error) == (
            "CONCURRENCY: model core is at its ideal load of 8 concurrent requests"
        )

    async def test_admission_store_error_fails_open_once_and_skips_release(
        self, caplog
    ):
        caplog.set_level(logging.WARNING, logger="app.services.concurrency_limit")
        store = SimpleNamespace(
            try_admit=AsyncMock(side_effect=RuntimeError("redis down")),
            release=AsyncMock(),
        )
        resolve = AsyncMock(return_value=EffectivePolicy(ideal=8, user_limit=2))
        with (
            patch.object(concurrency_limit, "concurrency_store", store),
            patch.object(concurrency_limit, "resolve_policy", resolve),
        ):
            first = await acquire_lease("core", api_key_id="k1")
            second = await acquire_lease("core", api_key_id="k2")
        assert first.active is False
        assert second.active is False
        assert first.alias == "core"
        assert first.actor == "k1"
        assert second.actor == "k2"
        await first.release()
        store.release.assert_not_awaited()
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "Concurrency admission unavailable" in warnings[0].getMessage()

    async def test_policy_resolution_error_fails_open_before_store_call(self):
        store = SimpleNamespace(
            try_admit=AsyncMock(),
            release=AsyncMock(),
        )
        resolve = AsyncMock(side_effect=PolicyUnavailableError("db down"))
        with (
            patch.object(concurrency_limit, "concurrency_store", store),
            patch.object(concurrency_limit, "resolve_policy", resolve),
        ):
            lease = await acquire_lease("core", api_key_id="k1")
        assert lease.active is False
        store.try_admit.assert_not_awaited()
        await lease.release()
        store.release.assert_not_awaited()

    async def test_unexpected_policy_error_propagates(self):
        store = SimpleNamespace(
            try_admit=AsyncMock(),
            release=AsyncMock(),
        )
        resolve = AsyncMock(side_effect=RuntimeError("unexpected policy bug"))
        with (
            patch.object(concurrency_limit, "concurrency_store", store),
            patch.object(concurrency_limit, "resolve_policy", resolve),
            pytest.raises(RuntimeError, match="unexpected policy bug"),
        ):
            await acquire_lease("core", api_key_id="k1")
        store.try_admit.assert_not_awaited()
        store.release.assert_not_awaited()

    async def test_unlimited_policy_still_admits_with_disabled_checks(self):
        store = SimpleNamespace(
            try_admit=AsyncMock(return_value=AdmissionResult(allowed=True))
        )
        resolve = AsyncMock(return_value=EffectivePolicy())
        with (
            patch.object(concurrency_limit, "concurrency_store", store),
            patch.object(concurrency_limit, "resolve_policy", resolve),
        ):
            lease = await acquire_lease("core", api_key_id="k1")
        assert lease.active is True
        store.try_admit.assert_awaited_once_with(
            "core", "k1", ideal=None, user_limit=None
        )

    async def test_real_policy_failure_returns_inactive_lease_without_store_call(
        self, caplog
    ):
        caplog.set_level(logging.WARNING)
        store = SimpleNamespace(
            try_admit=AsyncMock(),
            release=AsyncMock(),
        )
        with (
            patch(
                "app.services.concurrency_policy.redis_client",
                side_effect=RuntimeError("redis down"),
            ),
            patch.object(concurrency_limit, "concurrency_store", store),
        ):
            lease = await acquire_lease("core", api_key_id="k1")
        assert lease.active is False
        store.try_admit.assert_not_awaited()
        await lease.release()
        store.release.assert_not_awaited()
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "Concurrency policy unavailable" in warnings[0].getMessage()

    async def test_policy_cache_write_failure_still_enforces_resolved_policy(self):
        class _FailingCacheWriteRedis:
            async def get(self, key):
                return None

            async def set(self, *args, **kwargs):
                raise RuntimeError("redis down")

        store = SimpleNamespace(
            try_admit=AsyncMock(return_value=AdmissionResult(allowed=True))
        )
        with (
            patch(
                "app.services.concurrency_policy.redis_client",
                return_value=_FailingCacheWriteRedis(),
            ),
            patch(
                "app.services.concurrency_policy.concurrency_ideal_db.get",
                AsyncMock(return_value=ConcurrencyIdeal(alias="core", ideal=8)),
            ),
            patch(
                "app.services.concurrency_policy.api_key_db.get",
                AsyncMock(
                    return_value=ApiKey(
                        endpoint_id="ep-1",
                        name="key-a",
                        concurrency_overrides={"core": 2},
                    )
                ),
            ),
            patch.object(concurrency_limit, "concurrency_store", store),
        ):
            lease = await acquire_lease("core", api_key_id="k1")

        assert lease.active is True
        store.try_admit.assert_awaited_once_with("core", "k1", ideal=8, user_limit=2)

    async def test_cancellation_during_admission_releases_admitted_slot(self):
        started = asyncio.Event()
        finish = asyncio.Event()
        released = []

        class _CancelDuringAdmitStore:
            async def try_admit(self, alias, actor, *, ideal=None, user_limit=None):
                started.set()
                await finish.wait()
                return AdmissionResult(allowed=True)

            async def release(self, alias, actor):
                released.append((alias, actor))

        store = _CancelDuringAdmitStore()
        resolve = AsyncMock(return_value=EffectivePolicy())
        with (
            patch.object(concurrency_limit, "concurrency_store", store),
            patch.object(concurrency_limit, "resolve_policy", resolve),
        ):
            task = asyncio.create_task(acquire_lease("core", api_key_id="k1"))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            finish.set()
            for _ in range(20):
                await asyncio.sleep(0)
        resolve.assert_awaited_once_with("k1", "core", raise_on_error=True)
        assert released == [("core", "k1")]

    async def test_cancellation_during_denied_admission_does_not_release(self):
        started = asyncio.Event()
        finish = asyncio.Event()
        released = []

        class _CancelDuringAdmitStore:
            async def try_admit(self, alias, actor, *, ideal=None, user_limit=None):
                started.set()
                await finish.wait()
                return AdmissionResult(
                    allowed=False,
                    reason=REASON_IDEAL,
                    model_active=1,
                    user_active=1,
                )

            async def release(self, alias, actor):
                released.append((alias, actor))

        store = _CancelDuringAdmitStore()
        resolve = AsyncMock(return_value=EffectivePolicy(ideal=1))
        with (
            patch.object(concurrency_limit, "concurrency_store", store),
            patch.object(concurrency_limit, "resolve_policy", resolve),
        ):
            task = asyncio.create_task(acquire_lease("core", api_key_id="k1"))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            finish.set()
            for _ in range(20):
                await asyncio.sleep(0)
        assert released == []


class TestGatewayAdmit:
    async def test_exact_alias_is_passed_to_acquire_lease(self):
        gateway = OpenAIGateway()
        lease = SimpleNamespace(name="lease")
        acquire = AsyncMock(return_value=lease)
        with (
            patch(
                "app.gateway.registry_store.get_all_model_names",
                AsyncMock(return_value=["core"]),
            ),
            patch(
                "app.gateway.registry_store.get_instances_for_model",
                AsyncMock(return_value=[SimpleNamespace()]),
            ),
            patch("app.gateway.acquire_lease", acquire),
        ):
            result = await gateway.admit(
                "core", model_patterns=None, api_key_id="k1", api_key_name="team"
            )
        assert result is lease
        acquire.assert_awaited_once_with("core", api_key_id="k1", api_key_name="team")

    async def test_prefix_alias_is_admitted_under_the_registry_alias(self):
        gateway = OpenAIGateway()
        lease = SimpleNamespace(name="lease")
        acquire = AsyncMock(return_value=lease)
        with (
            patch(
                "app.gateway.registry_store.get_all_model_names",
                AsyncMock(return_value=["qwen3.6:35b"]),
            ),
            patch(
                "app.gateway.registry_store.get_instances_for_model",
                AsyncMock(return_value=[SimpleNamespace()]),
            ),
            patch("app.gateway.acquire_lease", acquire),
        ):
            result = await gateway.admit(
                "qwen3.6", model_patterns=None, api_key_id="k1"
            )
        assert result is lease
        acquire.assert_awaited_once_with(
            "qwen3.6:35b", api_key_id="k1", api_key_name=None
        )

    async def test_unknown_model_skips_admission(self):
        gateway = OpenAIGateway()
        acquire = AsyncMock()
        with (
            patch(
                "app.gateway.registry_store.get_all_model_names",
                AsyncMock(return_value=[]),
            ),
            patch(
                "app.gateway.registry_store.get_instances_for_model",
                AsyncMock(return_value=[]),
            ),
            patch("app.gateway.acquire_lease", acquire),
        ):
            result = await gateway.admit(
                "missing", model_patterns=None, api_key_id="k1"
            )
        assert result is None
        acquire.assert_not_awaited()

    async def test_registry_lookup_failure_skips_admission_fail_open(self):
        gateway = OpenAIGateway()
        acquire = AsyncMock()
        with (
            patch(
                "app.gateway.registry_store.get_all_model_names",
                AsyncMock(side_effect=RuntimeError("redis down")),
            ),
            patch("app.gateway.acquire_lease", acquire),
        ):
            result = await gateway.admit("core", model_patterns=None, api_key_id="k1")
        assert result is None
        acquire.assert_not_awaited()

    async def test_registry_lookup_failure_warns_once_across_requests(self, caplog):
        caplog.set_level(logging.WARNING, logger="app.gateway")
        gateway = OpenAIGateway()
        acquire = AsyncMock()
        with (
            patch(
                "app.gateway.registry_store.get_all_model_names",
                AsyncMock(side_effect=RuntimeError("redis down")),
            ),
            patch("app.gateway.acquire_lease", acquire),
        ):
            first = await gateway.admit("core", model_patterns=None, api_key_id="k1")
            second = await gateway.admit("wind", model_patterns=None, api_key_id="k2")
        assert first is None
        assert second is None
        acquire.assert_not_awaited()
        warnings = [
            record
            for record in caplog.records
            if record.levelno == logging.WARNING and record.name == "app.gateway"
        ]
        assert len(warnings) == 1
        message = warnings[0].getMessage()
        assert "Concurrency admission skipped; alias resolution failed" in message
        assert "redis down" in message

    async def test_virtual_model_is_admitted_under_resolved_target_alias(self):
        gateway = OpenAIGateway()
        lease = SimpleNamespace(name="lease")
        acquire = AsyncMock(return_value=lease)
        registry = {
            "hidden-internal:8b": [
                SimpleNamespace(context_size=4096, capabilities=None)
            ]
        }
        with (
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team-chat", ["hidden-internal:8b"])],
            ),
            patch(
                "app.gateway.registry_store.get_all_model_names",
                AsyncMock(return_value=["hidden-internal:8b"]),
            ),
            patch(
                "app.gateway.registry_store.get_instances_for_model",
                AsyncMock(return_value=registry["hidden-internal:8b"]),
            ),
            patch("app.gateway.acquire_lease", acquire),
        ):
            result = await gateway.admit(
                "team-chat",
                model_patterns=["team*"],
                api_key_id="k1",
                api_key_name="team",
            )
        assert result is lease
        acquire.assert_awaited_once_with(
            "hidden-internal:8b", api_key_id="k1", api_key_name="team"
        )

    async def test_virtual_model_without_available_target_skips_admission(self):
        gateway = OpenAIGateway()
        acquire = AsyncMock()
        with (
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team-chat", ["gone:8b"])],
            ),
            patch(
                "app.gateway.registry_store.get_all_model_names",
                AsyncMock(return_value=[]),
            ),
            patch(
                "app.gateway.registry_store.get_instances_for_model",
                AsyncMock(return_value=[]),
            ),
            patch("app.gateway.acquire_lease", acquire),
        ):
            result = await gateway.admit(
                "team-chat", model_patterns=None, api_key_id="k1"
            )
        assert result is None
        acquire.assert_not_awaited()

    async def test_management_traffic_passes_no_key_id(self):
        gateway = OpenAIGateway()
        lease = SimpleNamespace(name="lease")
        acquire = AsyncMock(return_value=lease)
        with (
            patch(
                "app.gateway.registry_store.get_all_model_names",
                AsyncMock(return_value=["core"]),
            ),
            patch(
                "app.gateway.registry_store.get_instances_for_model",
                AsyncMock(return_value=[SimpleNamespace()]),
            ),
            patch("app.gateway.acquire_lease", acquire),
        ):
            result = await gateway.admit(
                "core", model_patterns=None, api_key_id=None, api_key_name=None
            )
        assert result is lease
        acquire.assert_awaited_once_with("core", api_key_id=None, api_key_name=None)

    async def test_virtual_name_falls_back_to_registry_alias_when_unscoped(self):
        gateway = OpenAIGateway()
        lease = SimpleNamespace(name="lease")
        acquire = AsyncMock(return_value=lease)
        with (
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team-chat", ["core"])],
            ),
            patch.object(
                OpenAIGateway,
                "_resolve_virtual",
                AsyncMock(return_value=(None, {}, None)),
            ),
            patch(
                "app.gateway.registry_store.get_all_model_names",
                AsyncMock(return_value=["team-chat"]),
            ),
            patch(
                "app.gateway.registry_store.get_instances_for_model",
                AsyncMock(return_value=[SimpleNamespace()]),
            ),
            patch("app.gateway.acquire_lease", acquire),
        ):
            result = await gateway.admit(
                "team-chat", model_patterns=None, api_key_id="k1"
            )
        assert result is lease
        acquire.assert_awaited_once_with(
            "team-chat", api_key_id="k1", api_key_name=None
        )

    async def test_scoped_out_model_skips_admission(self):
        gateway = OpenAIGateway()
        acquire = AsyncMock()
        with (
            patch(
                "app.gateway.registry_store.get_all_model_names",
                AsyncMock(return_value=["core"]),
            ),
            patch(
                "app.gateway.registry_store.get_instances_for_model",
                AsyncMock(return_value=[SimpleNamespace()]),
            ),
            patch("app.gateway.acquire_lease", acquire),
        ):
            result = await gateway.admit(
                "core", model_patterns=["other*"], api_key_id="k1"
            )
        assert result is None
        acquire.assert_not_awaited()

    async def test_scoped_out_virtual_skips_admission(self):
        gateway = OpenAIGateway()
        acquire = AsyncMock()
        with (
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team-chat", ["core"])],
            ),
            patch(
                "app.gateway.registry_store.get_all_model_names",
                AsyncMock(return_value=["core"]),
            ),
            patch(
                "app.gateway.registry_store.get_instances_for_model",
                AsyncMock(
                    return_value=[SimpleNamespace(context_size=4096, capabilities=None)]
                ),
            ),
            patch("app.gateway.acquire_lease", acquire),
        ):
            result = await gateway.admit(
                "team-chat", model_patterns=["other*"], api_key_id="k1"
            )
        assert result is None
        acquire.assert_not_awaited()

    async def test_admission_resolves_alias_without_loading_the_full_registry(self):
        gateway = OpenAIGateway()
        lease = SimpleNamespace(name="lease")
        acquire = AsyncMock(return_value=lease)
        instances = {
            "qwen3.6:00b": [],
            "qwen3.6:35b": [SimpleNamespace(context_size=4096, capabilities=None)],
            "core": [SimpleNamespace(context_size=4096, capabilities=None)],
            "hidden-internal:8b": [
                SimpleNamespace(context_size=4096, capabilities=None)
            ],
        }
        with (
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team-chat", ["hidden-internal:8b"])],
            ),
            patch(
                "app.gateway.registry_store.get_registry",
                AsyncMock(side_effect=RuntimeError("get_registry must not be used")),
            ) as get_registry,
            patch(
                "app.gateway.registry_store.get_all_model_names",
                AsyncMock(
                    return_value=[
                        "qwen3.6:00b",
                        "qwen3.6:35b",
                        "core",
                        "hidden-internal:8b",
                    ]
                ),
            ),
            patch(
                "app.gateway.registry_store.get_instances_for_model",
                AsyncMock(side_effect=instances.get),
            ),
            patch("app.gateway.acquire_lease", acquire),
        ):
            exact = await gateway.admit("core", model_patterns=None, api_key_id="k1")
            prefix = await gateway.admit(
                "qwen3.6", model_patterns=None, api_key_id="k1"
            )
            virtual = await gateway.admit(
                "team-chat", model_patterns=["team*"], api_key_id="k1"
            )
        assert exact is lease
        assert prefix is lease
        assert virtual is lease
        get_registry.assert_not_called()
        assert [call.args[0] for call in acquire.await_args_list] == [
            "core",
            "qwen3.6:35b",
            "hidden-internal:8b",
        ]


class TestGatewayLeaseLifecycle:
    async def test_route_request_admits_before_request_start_and_releases(self):
        gateway = OpenAIGateway()
        events = []
        store = SimpleNamespace(release=AsyncMock())
        lease = ConcurrencyLease(alias="core", actor="k1", store=store)

        async def admit(*_args, **_kwargs):
            events.append("admit")
            return lease

        with (
            _gateway_harness(
                gateway,
                response=_FakeResponse(200, payload={"ok": True}),
                events=events,
            ),
            patch.object(gateway, "admit", AsyncMock(side_effect=admit)) as admit_mock,
        ):
            result = await gateway.route_request(
                "core",
                "/v1/chat/completions",
                {"model": "core"},
                api_key_id="k1",
                api_key_name="team",
            )
        assert result == {"ok": True}
        assert events[0] == "admit"
        assert events[1] == WSMessageType.REQUEST_START
        admit_mock.assert_awaited_once()
        assert admit_mock.await_args.kwargs["api_key_id"] == "k1"
        assert admit_mock.await_args.kwargs["api_key_name"] == "team"
        store.release.assert_awaited_once_with("core", "k1")

    async def test_route_request_releases_passed_lease_on_success(self):
        gateway = OpenAIGateway()
        store = SimpleNamespace(release=AsyncMock())
        lease = ConcurrencyLease(alias="core", actor="k1", store=store)
        with _gateway_harness(
            gateway, response=_FakeResponse(200, payload={"ok": True})
        ):
            result = await gateway.route_request(
                "core", "/v1/chat/completions", {"model": "core"}, lease=lease
            )
        assert result == {"ok": True}
        assert lease.released is True
        store.release.assert_awaited_once_with("core", "k1")

    async def test_route_request_releases_lease_on_upstream_error(self):
        gateway = OpenAIGateway()
        store = SimpleNamespace(release=AsyncMock())
        lease = ConcurrencyLease(alias="core", actor="k1", store=store)
        with (
            _gateway_harness(gateway, response=_FakeResponse(400, body=b"bad request")),
            pytest.raises(ValueError),
        ):
            await gateway.route_request(
                "core", "/v1/chat/completions", {"model": "core"}, lease=lease
            )
        assert lease.released is True
        store.release.assert_awaited_once_with("core", "k1")

    async def test_route_request_releases_lease_on_connect_error(self, monkeypatch):
        monkeypatch.setattr(settings, "route_max_attempts", 1)
        gateway = OpenAIGateway()
        store = SimpleNamespace(release=AsyncMock())
        lease = ConcurrencyLease(alias="core", actor="k1", store=store)
        with (
            _gateway_harness(
                gateway, post_error=aiohttp.ClientConnectionError("no upstream")
            ),
            pytest.raises(ValueError),
        ):
            await gateway.route_request(
                "core", "/v1/chat/completions", {"model": "core"}, lease=lease
            )
        assert lease.released is True
        store.release.assert_awaited_once_with("core", "k1")

    async def test_route_request_fail_open_still_proceeds_without_release(self):
        gateway = OpenAIGateway()
        store = SimpleNamespace(
            try_admit=AsyncMock(side_effect=RuntimeError("redis down")),
            release=AsyncMock(),
        )
        with (
            patch.object(concurrency_limit, "concurrency_store", store),
            patch.object(
                concurrency_limit,
                "resolve_policy",
                AsyncMock(return_value=EffectivePolicy(ideal=8, user_limit=2)),
            ),
            patch(
                "app.gateway.registry_store.get_all_model_names",
                AsyncMock(return_value=["core"]),
            ),
            patch(
                "app.gateway.registry_store.get_instances_for_model",
                AsyncMock(return_value=[_registry_entry()]),
            ),
            _gateway_harness(
                gateway, response=_FakeResponse(200, payload={"ok": True})
            ),
        ):
            result = await gateway.route_request(
                "core", "/v1/chat/completions", {"model": "core"}, api_key_id="k1"
            )
        assert result == {"ok": True}
        store.try_admit.assert_awaited_once()
        store.release.assert_not_awaited()

    async def test_route_request_denial_raises_before_request_start(self):
        gateway = OpenAIGateway()
        with (
            _gateway_harness(gateway) as harness,
            patch.object(
                gateway, "admit", AsyncMock(side_effect=_ideal_error())
            ) as admit_mock,
            pytest.raises(ConcurrencyLimitError) as raised,
        ):
            await gateway.route_request(
                "core", "/v1/chat/completions", {"model": "core"}
            )
        assert str(raised.value) == (
            "CONCURRENCY: model core is at its ideal load of 8 concurrent requests"
        )
        admit_mock.assert_awaited_once()
        assert harness.events == []
        harness.find.assert_not_awaited()

    async def test_stream_request_holds_lease_until_stream_finishes(self):
        gateway = OpenAIGateway()
        store = SimpleNamespace(release=AsyncMock())
        lease = ConcurrencyLease(alias="core", actor="k1", store=store)
        response = _FakeResponse(
            chunks=[b'data: {"a": 1}\n', b"\n", b'data: {"a": 2}\n', b"\n"]
        )
        with _gateway_harness(gateway, response=response):
            stream = gateway.stream_request(
                "core",
                "/v1/chat/completions",
                {"model": "core", "stream": True},
                lease=lease,
            )
            first = await stream.__anext__()
            assert b'"a": 1' in first
            assert lease.released is False
            store.release.assert_not_awaited()
            rest = [chunk async for chunk in stream]
        assert any(b'"a": 2' in chunk for chunk in rest)
        assert lease.released is True
        store.release.assert_awaited_once_with("core", "k1")

    async def test_stream_request_releases_lease_on_generator_exit(self):
        gateway = OpenAIGateway()
        store = SimpleNamespace(release=AsyncMock())
        lease = ConcurrencyLease(alias="core", actor="k1", store=store)
        response = _FakeResponse(
            chunks=[b'data: {"a": 1}\n', b"\n", b'data: {"a": 2}\n', b"\n"]
        )
        with _gateway_harness(gateway, response=response):
            stream = gateway.stream_request(
                "core",
                "/v1/chat/completions",
                {"model": "core", "stream": True},
                lease=lease,
            )
            first = await stream.__anext__()
            assert b'"a": 1' in first
            await stream.aclose()
        assert lease.released is True
        store.release.assert_awaited_once_with("core", "k1")

    async def test_stream_request_cancellation_releases_lease(self):
        gateway = OpenAIGateway()
        store = SimpleNamespace(release=AsyncMock())
        lease = ConcurrencyLease(alias="core", actor="k1", store=store)
        hold = asyncio.Event()
        hold_started = asyncio.Event()
        response = _FakeResponse(
            chunks=[
                b'data: {"a": 1}\n',
                b"\n",
                b'data: {"a": 2}\n',
                b"\n",
            ],
            hold=hold,
            hold_started=hold_started,
        )
        with _gateway_harness(gateway, response=response):
            stream = gateway.stream_request(
                "core",
                "/v1/chat/completions",
                {"model": "core", "stream": True},
                lease=lease,
            )
            first = await stream.__anext__()
            assert b'"a": 1' in first
            pending = asyncio.create_task(stream.__anext__())
            await hold_started.wait()
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            for _ in range(10):
                await asyncio.sleep(0)
            hold.set()
        assert lease.released is True
        store.release.assert_awaited_once_with("core", "k1")

    async def test_stream_request_denial_raises_before_request_start(self):
        gateway = OpenAIGateway()
        with _gateway_harness(gateway) as harness:
            stream = gateway.stream_request(
                "core", "/v1/chat/completions", {"model": "core", "stream": True}
            )
            with (
                patch.object(
                    gateway, "admit", AsyncMock(side_effect=_ideal_error())
                ) as admit_mock,
                pytest.raises(ConcurrencyLimitError),
            ):
                await stream.__anext__()
        admit_mock.assert_awaited_once()
        assert harness.events == []
        harness.find.assert_not_awaited()

    async def test_unknown_model_skips_admission_and_keeps_routing_error_path(
        self,
    ):
        gateway = OpenAIGateway()
        acquire = AsyncMock()
        with (
            patch(
                "app.gateway.registry_store.get_all_model_names",
                AsyncMock(return_value=[]),
            ),
            patch(
                "app.gateway.registry_store.get_instances_for_model",
                AsyncMock(return_value=[]),
            ),
            patch("app.gateway.acquire_lease", acquire),
            _gateway_harness(gateway) as harness,
            pytest.raises(ValueError),
        ):
            harness.find.return_value = None
            await gateway.route_request(
                "missing", "/v1/chat/completions", {"model": "missing"}
            )
        acquire.assert_not_awaited()

    async def test_route_request_explicit_none_skips_admission(self):
        gateway = OpenAIGateway()
        with (
            _gateway_harness(
                gateway, response=_FakeResponse(200, payload={"ok": True})
            ),
            patch.object(gateway, "admit", AsyncMock()) as admit,
        ):
            result = await gateway.route_request(
                "core",
                "/v1/chat/completions",
                {"model": "core"},
                lease=None,
            )
        assert result == {"ok": True}
        admit.assert_not_awaited()

    async def test_stream_request_explicit_none_skips_admission(self):
        gateway = OpenAIGateway()
        response = _FakeResponse(chunks=[b'data: {"a": 1}\n', b"\n"])
        with (
            _gateway_harness(gateway, response=response),
            patch.object(gateway, "admit", AsyncMock()) as admit,
        ):
            stream = gateway.stream_request(
                "core",
                "/v1/chat/completions",
                {"model": "core", "stream": True},
                lease=None,
            )
            chunks = [chunk async for chunk in stream]
        admit.assert_not_awaited()
        assert any(b'"a": 1' in chunk for chunk in chunks)

    async def test_route_request_cancellation_releases_lease(self):
        gateway = OpenAIGateway()
        store = SimpleNamespace(release=AsyncMock())
        lease = ConcurrencyLease(alias="core", actor="k1", store=store)
        with (
            patch.object(OpenAIGateway, "_broadcast_routing_event", AsyncMock()),
            patch.object(
                OpenAIGateway,
                "_ensure_session",
                AsyncMock(side_effect=asyncio.CancelledError),
            ),
            patch.object(OpenAIGateway, "_schedule_abandoned_request", MagicMock()),
            pytest.raises(asyncio.CancelledError),
        ):
            await gateway.route_request(
                "core",
                "/v1/chat/completions",
                {"model": "core"},
                lease=lease,
            )
        assert lease.released is True
        store.release.assert_awaited_once_with("core", "k1")

    @pytest.mark.parametrize("streaming", [False, True], ids=["route", "stream"])
    async def test_release_cancellation_keeps_the_in_flight_abandon_reason(
        self, streaming
    ):
        """A CancelledError from release() must not replace the in-flight
        exception as the reason the abandoned request is scheduled with."""
        gateway = OpenAIGateway()
        schedule = MagicMock()
        store = SimpleNamespace(release=AsyncMock(side_effect=asyncio.CancelledError))
        lease = ConcurrencyLease(alias="core", actor="k1", store=store)

        async def _fake_broadcast(self, event, **_kwargs):
            if event["type"] == WSMessageType.REQUEST_START:
                task = asyncio.get_running_loop().create_task(asyncio.sleep(0))
                self._request_heartbeats[event["data"]["request_id"]] = task

        with (
            patch.object(OpenAIGateway, "_broadcast_routing_event", _fake_broadcast),
            patch.object(
                OpenAIGateway, "_ensure_session", AsyncMock(return_value=None)
            ),
            patch.object(
                OpenAIGateway,
                "_resolve_virtual",
                AsyncMock(return_value=(None, None, None)),
            ),
            patch.object(
                OpenAIGateway, "_find_instance_or_retry", AsyncMock(return_value=None)
            ),
            patch.object(OpenAIGateway, "_emit_error", AsyncMock()),
            patch.object(OpenAIGateway, "_schedule_abandoned_request", schedule),
            pytest.raises(asyncio.CancelledError),
        ):
            gateway.session = object()  # type: ignore[assignment]
            if streaming:
                stream = gateway.stream_request(
                    "core", "/v1/chat/completions", {}, lease=lease
                )
                await stream.__anext__()
            else:
                await gateway.route_request(
                    "core", "/v1/chat/completions", {}, lease=lease
                )

        schedule.assert_called_once()
        assert schedule.call_args.kwargs["reason"] == (
            "ValueError: Model 'core' not found or no instances available"
        )

    async def test_safe_stream_releases_lease_when_response_never_starts(self):
        store = SimpleNamespace(release=AsyncMock())
        lease = ConcurrencyLease(alias="core", actor="k1", store=store)
        response = openai_routes._safe_stream(
            "core",
            "/v1/chat/completions",
            {"model": "core", "stream": True},
            "127.0.0.1",
            None,
            None,
            lease=lease,
        )
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "root_path": "",
            "headers": [],
            "client": ("127.0.0.1", 12345),
            "server": ("test", 80),
        }

        async def receive():
            await asyncio.Event().wait()

        async def send(message):
            if message["type"] == "http.response.start":
                raise OSError("client disconnected before body started")

        with pytest.raises(ClientDisconnect):
            await response(scope, receive, send)
        assert lease.released is True
        store.release.assert_awaited_once_with("core", "k1")

    async def test_safe_stream_releases_lease_when_stream_close_raises(self):
        store = SimpleNamespace(release=AsyncMock())
        lease = ConcurrencyLease(alias="core", actor="k1", store=store)

        class _CloseFailsStream:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

            async def aclose(self):
                raise RuntimeError("close failed")

        with patch(
            "app.routes.openai.gateway.stream_request",
            return_value=_CloseFailsStream(),
        ):
            response = openai_routes._safe_stream(
                "core",
                "/v1/chat/completions",
                {"model": "core", "stream": True},
                "127.0.0.1",
                None,
                None,
                lease=lease,
            )
            with pytest.raises(RuntimeError, match="close failed"):
                async for _ in response.body_iterator:
                    pass
        assert lease.released is True
        store.release.assert_awaited_once_with("core", "k1")

    async def test_safe_stream_cancellation_releases_lease(self):
        store = SimpleNamespace(release=AsyncMock())
        lease = ConcurrencyLease(alias="core", actor="k1", store=store)
        started = asyncio.Event()
        wait = asyncio.Event()

        class _BlockingStream:
            def __init__(self):
                self._first = True
                self.closed = False

            def __aiter__(self):
                return self

            async def __anext__(self):
                if self._first:
                    self._first = False
                    return b'data: {"a": 1}\n\n'
                started.set()
                await wait.wait()
                raise StopAsyncIteration

            async def aclose(self):
                self.closed = True

        stream = _BlockingStream()
        with patch("app.routes.openai.gateway.stream_request", return_value=stream):
            response = openai_routes._safe_stream(
                "core",
                "/v1/chat/completions",
                {"model": "core", "stream": True},
                "127.0.0.1",
                None,
                None,
                lease=lease,
            )
            first = await response.body_iterator.__anext__()
            assert b'"a": 1' in first
            assert lease.released is False
            pending = asyncio.create_task(response.body_iterator.__anext__())
            await started.wait()
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            for _ in range(10):
                await asyncio.sleep(0)
        assert stream.closed is True
        assert lease.released is True
        store.release.assert_awaited_once_with("core", "k1")

    async def test_safe_stream_with_real_stream_request_releases_once(self):
        gateway = OpenAIGateway()
        store = SimpleNamespace(release=AsyncMock())
        lease = ConcurrencyLease(alias="core", actor="k1", store=store)
        response = _FakeResponse(chunks=[b'data: {"a": 1}\n', b"\n"])
        with (
            patch.object(openai_routes, "gateway", gateway),
            _gateway_harness(gateway, response=response),
        ):
            streaming = openai_routes._safe_stream(
                "core",
                "/v1/chat/completions",
                {"model": "core", "stream": True},
                "127.0.0.1",
                None,
                None,
                lease=lease,
            )
            chunks = [chunk async for chunk in streaming.body_iterator]
        assert any(b'"a": 1' in chunk for chunk in chunks)
        assert lease.released is True
        store.release.assert_awaited_once_with("core", "k1")


def _endpoint():
    return SimpleNamespace(
        id="ep-1",
        name="test-endpoint",
        serve_all_models=True,
        model_patterns=[],
    )


@pytest.fixture
async def client():
    with (
        patch(
            "app.auth._resolve_endpoint",
            AsyncMock(return_value=(_endpoint(), "key-1", "team-alpha")),
        ),
        patch("app.auth._touch_last_used", AsyncMock()),
        patch("app.auth.rate_limit_store.hit", AsyncMock(return_value=(True, 0))),
    ):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac


def _auth_headers():
    return {"Authorization": "Bearer sk-test"}


def _assert_concurrency_envelope(response, error):
    assert response.status_code == 429
    assert response.headers["retry-after"] == "1"
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {
        "error": {
            "message": str(error),
            "type": "rate_limit_error",
            "param": None,
            "code": "rate_limit_exceeded",
        }
    }


NON_STREAM_CASES = [
    (
        "/v1/chat/completions",
        {"model": "core", "messages": [{"role": "user", "content": "hi"}]},
    ),
    ("/v1/completions", {"model": "core", "prompt": "hi"}),
    ("/v1/classify", {"model": "core", "input": "hi"}),
    ("/v1/embeddings", {"model": "core", "input": "hi"}),
    ("/v1/rerank", {"model": "core", "query": "hi", "documents": ["a"]}),
    (
        "/v1/systemone",
        {
            "model": "core",
            "state": "The message is calm.",
            "questions": {
                "tone": {
                    "type": "choice",
                    "instructions": "What is the tone?",
                    "criteria": {"calm": "neutral", "angry": "hostile"},
                }
            },
        },
    ),
]

STREAM_CASES = [
    (
        "/v1/chat/completions",
        {
            "model": "core",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    ),
    ("/v1/completions", {"model": "core", "prompt": "hi", "stream": True}),
]


@pytest.mark.parametrize(("path", "payload"), NON_STREAM_CASES)
async def test_non_stream_routes_return_429_concurrency_envelope(client, path, payload):
    error = _ideal_error()
    with patch.object(
        openai_routes.gateway, "route_request", AsyncMock(side_effect=error)
    ) as route:
        response = await client.post(path, headers=_auth_headers(), json=payload)
    _assert_concurrency_envelope(response, error)
    route.assert_awaited_once()


@pytest.mark.parametrize(("path", "payload"), STREAM_CASES)
async def test_streaming_routes_return_429_not_sse(client, path, payload):
    error = _ideal_error()
    with (
        patch.object(
            openai_routes.gateway, "admit", AsyncMock(side_effect=error)
        ) as admit,
        patch.object(openai_routes.gateway, "stream_request", AsyncMock()) as stream,
    ):
        response = await client.post(path, headers=_auth_headers(), json=payload)
    _assert_concurrency_envelope(response, error)
    assert "text/event-stream" not in response.headers["content-type"]
    admit.assert_awaited_once()
    stream.assert_not_awaited()


async def test_audio_transcription_route_returns_429_concurrency_envelope(client):
    error = _ideal_error("whisper-large-v3", 2)
    wav = b"RIFF" + (36).to_bytes(4, "little") + b"WAVEfmt "
    with patch.object(
        openai_routes.gateway, "route_request", AsyncMock(side_effect=error)
    ) as route:
        response = await client.post(
            "/v1/audio/transcriptions",
            headers=_auth_headers(),
            data={"model": "whisper-large-v3"},
            files={"file": ("sample.wav", wav, "audio/wav")},
        )
    _assert_concurrency_envelope(response, error)
    route.assert_awaited_once()


async def test_user_level_denial_returns_429_concurrency_envelope(client):
    error = _user_error(actor="team-alpha")
    with patch.object(
        openai_routes.gateway, "route_request", AsyncMock(side_effect=error)
    ):
        response = await client.post(
            "/v1/chat/completions",
            headers=_auth_headers(),
            json={"model": "core", "messages": [{"role": "user", "content": "hi"}]},
        )
    _assert_concurrency_envelope(response, error)
    assert response.json()["error"]["message"] == (
        "CONCURRENCY: API key 'team-alpha' is at its concurrency limit of 2 "
        "for model core"
    )


@pytest.mark.parametrize(("path", "payload"), STREAM_CASES)
async def test_streaming_routes_admit_before_streaming_and_pass_lease(
    client, path, payload
):
    store = SimpleNamespace(release=AsyncMock())
    lease = ConcurrencyLease(alias="core", actor="key-1", store=store)
    fake_stream = _FakeStream([b'data: {"ok": true}\n\n'])
    with (
        patch.object(
            openai_routes.gateway, "admit", AsyncMock(return_value=lease)
        ) as admit,
        patch.object(
            openai_routes.gateway, "stream_request", return_value=fake_stream
        ) as stream,
    ):
        response = await client.post(path, headers=_auth_headers(), json=payload)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert b'data: {"ok": true}' in response.content
    admit.assert_awaited_once()
    assert admit.await_args.args[0] == "core"
    assert admit.await_args.kwargs["api_key_id"] == "key-1"
    assert admit.await_args.kwargs["api_key_name"] == "team-alpha"
    assert admit.await_args.kwargs["model_patterns"] is None
    stream.assert_called_once()
    assert stream.call_args.kwargs["lease"] is lease
    store.release.assert_awaited_once_with("core", "key-1")


async def test_streaming_route_skipped_admission_does_not_readmit(client):
    fake_stream = _FakeStream([b'data: {"ok": true}\n\n'])
    with (
        patch.object(
            openai_routes.gateway, "admit", AsyncMock(return_value=None)
        ) as admit,
        patch.object(
            openai_routes.gateway, "stream_request", return_value=fake_stream
        ) as stream,
    ):
        response = await client.post(
            "/v1/chat/completions",
            headers=_auth_headers(),
            json={
                "model": "core",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )
    assert response.status_code == 200
    assert b'data: {"ok": true}' in response.content
    admit.assert_awaited_once()
    stream.assert_called_once()
    assert stream.call_args.kwargs["lease"] is None
