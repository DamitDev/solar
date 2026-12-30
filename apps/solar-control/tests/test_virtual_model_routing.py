"""Tests for virtual model routing in the gateway (S-060)."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from app.gateway import (
    OpenAIGateway,
    UpstreamServiceError,
    VirtualModelUnavailableError,
)
from app.models import WSMessageType
from app.models.virtual_model import (
    VirtualModelContract,
    VirtualModelResponse,
)


def _vm(name, targets, contract=None):
    return VirtualModelResponse(
        id=f"00000000-0000-0000-0000-00000000000{name}",
        name=name,
        targets=list(targets),
        contract=contract or VirtualModelContract(),
    )


def _inst(ctx=4096, caps=None):
    return SimpleNamespace(context_size=ctx, capabilities=caps)


@pytest.fixture
def gateway():
    g = OpenAIGateway()
    g._ensure_session = AsyncMock()
    g.session = object()
    # These tests have no host to ask for usage: stub the last-generation probe
    # so a routed request cannot open a real poll session and resolve the
    # stubbed host over live DNS.
    g._fetch_last_generation_metrics = AsyncMock(return_value=None)
    return g


class TestResolveVirtual:
    @pytest.mark.anyio
    async def test_not_a_virtual_returns_none_no_reasons(self, gateway):
        with patch(
            "app.services.virtual_model_cache.virtual_model_cache.get_all",
            return_value=[],
        ):
            target, reasons, contract = await gateway._resolve_virtual("a:8b", None)
        assert target is None
        assert reasons == {}
        assert contract is None

    @pytest.mark.anyio
    async def test_first_target_selected_in_order(self, gateway):
        registry = {
            "first:8b": [_inst()],
            "second:8b": [_inst()],
        }
        with (
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team", ("first:8b", "second:8b"))],
            ),
            patch(
                "app.redis_state.registry_store.get_registry",
                new=AsyncMock(return_value=registry),
            ),
        ):
            target, reasons, _ = await gateway._resolve_virtual("team", None)
        assert target == "first:8b"
        assert reasons == {}

    @pytest.mark.anyio
    async def test_returns_contract_for_instance_filtering(self, gateway):
        contract = VirtualModelContract(context_size=200_000)
        registry = {"big:8b": [_inst(ctx=1_048_576)]}
        with (
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team", ("big:8b",), contract)],
            ),
            patch(
                "app.redis_state.registry_store.get_registry",
                new=AsyncMock(return_value=registry),
            ),
        ):
            target, _, returned = await gateway._resolve_virtual("team", None)
        assert target == "big:8b"
        assert returned is contract

    @pytest.mark.anyio
    async def test_empty_targets_explicitly_reported(self, gateway):
        with patch(
            "app.services.virtual_model_cache.virtual_model_cache.get_all",
            return_value=[_vm("hollow", ())],
        ):
            target, reasons, contract = await gateway._resolve_virtual("hollow", None)
        assert target is None
        assert reasons == {"<none>": "no targets configured"}
        assert contract is not None

    @pytest.mark.anyio
    async def test_dead_target_skipped(self, gateway):
        registry = {"second:8b": [_inst()]}
        with (
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team", ("dead:8b", "second:8b"))],
            ),
            patch(
                "app.redis_state.registry_store.get_registry",
                new=AsyncMock(return_value=registry),
            ),
        ):
            target, reasons, _ = await gateway._resolve_virtual("team", None)
        assert target == "second:8b"
        assert reasons["dead:8b"] == "unavailable"

    @pytest.mark.anyio
    async def test_contract_violating_target_skipped(self, gateway):
        registry = {
            "small:8b": [_inst(ctx=131_072)],
            "big:8b": [_inst(ctx=1_048_576)],
        }
        contract = VirtualModelContract(context_size=200_000)
        with (
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team", ("small:8b", "big:8b"), contract)],
            ),
            patch(
                "app.redis_state.registry_store.get_registry",
                new=AsyncMock(return_value=registry),
            ),
        ):
            target, reasons, _ = await gateway._resolve_virtual("team", None)
        assert target == "big:8b"
        assert reasons["small:8b"].startswith("contract_violation:")

    @pytest.mark.anyio
    async def test_unknown_capability_counts_as_violation(self, gateway):
        registry = {"quiet:8b": [_inst(ctx=1_048_576, caps=None)]}
        contract = VirtualModelContract(capabilities=["multimodal"])
        with (
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("vision", ("quiet:8b",), contract)],
            ),
            patch(
                "app.redis_state.registry_store.get_registry",
                new=AsyncMock(return_value=registry),
            ),
        ):
            target, reasons, _ = await gateway._resolve_virtual("vision", None)
        assert target is None
        assert reasons["quiet:8b"].startswith("contract_violation:")

    @pytest.mark.anyio
    async def test_unknown_context_size_serves_but_flags(self, gateway):
        """No reported context size: serve, don't skip (S-060 follow-up)."""
        registry = {"muted:8b": [_inst(ctx=None)]}
        contract = VirtualModelContract(context_size=200_000)
        with (
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team", ("muted:8b",), contract)],
            ),
            patch(
                "app.redis_state.registry_store.get_registry",
                new=AsyncMock(return_value=registry),
            ),
        ):
            target, reasons, _ = await gateway._resolve_virtual("team", None)
        assert target == "muted:8b"
        assert reasons == {}

    @pytest.mark.anyio
    async def test_all_targets_dead_yields_reasons(self, gateway):
        with (
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team", ("dead:8b", "gone:8b"))],
            ),
            patch(
                "app.redis_state.registry_store.get_registry",
                new=AsyncMock(return_value={}),
            ),
        ):
            target, reasons, _ = await gateway._resolve_virtual("team", None)
        assert target is None
        assert reasons == {"dead:8b": "unavailable", "gone:8b": "unavailable"}

    @pytest.mark.anyio
    async def test_scoped_endpoint_cannot_reach_hidden_virtual(self, gateway):
        """A scoped endpoint that doesn't match the virtual name gets nothing."""
        registry = {"first:8b": [_inst()]}
        with (
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team", ("first:8b",))],
            ),
            patch(
                "app.redis_state.registry_store.get_registry",
                new=AsyncMock(return_value=registry),
            ),
        ):
            target, reasons, _ = await gateway._resolve_virtual("team", ["other:*"])
        assert target is None
        assert reasons == {}

    @pytest.mark.anyio
    async def test_scoped_endpoint_matching_virtual_routes_beyond_scope(self, gateway):
        """The virtual is the scope boundary: targets bypass endpoint globs."""
        registry = {"hidden-internal:8b": [_inst()]}
        with (
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team", ("hidden-internal:8b",))],
            ),
            patch(
                "app.redis_state.registry_store.get_registry",
                new=AsyncMock(return_value=registry),
            ),
        ):
            target, _, _ = await gateway._resolve_virtual("team", ["team*"])
        assert target == "hidden-internal:8b"

    @pytest.mark.anyio
    async def test_route_request_clears_patterns_for_virtual_target(self, gateway):
        """A scoped endpoint holding only the virtual name must still reach
        the resolved target — patterns are cleared once resolution picked
        one (Commander's report: endpoint with team-chat but not the target)."""
        registry = {"hidden-internal:8b": [_inst()]}
        captured = {"patterns": "sentinel"}
        null_cm = AsyncMock()
        null_cm.__aenter__ = AsyncMock(return_value=None)
        null_cm.__aexit__ = AsyncMock(return_value=False)

        def fake_post(_url, **_kwargs):
            # The test's assertion is which patterns _find_instance_or_retry
            # received; the POST itself is out of scope, so fail it with the
            # exact exception type the routing loop treats as retryable.
            raise aiohttp.ClientConnectionError("no upstream in this test")

        ok_resp = MagicMock()
        ok_resp.status = 200
        ok_resp.json = AsyncMock(return_value={"ok": True})

        class _Ctx:
            def __init__(self, resp):
                self._resp = resp

            async def __aenter__(self):
                return self._resp

            async def __aexit__(self, *exc):
                return False

        def ok_post(_url, **_kwargs):
            return _Ctx(ok_resp)

        gateway.session = MagicMock(post=ok_post)

        async def fake_find(
            model, fe, attempted, retry, patterns, contract_filter=None
        ):
            captured["patterns"] = patterns
            return SimpleNamespace(
                host_id="h1",
                instance_id="i-1",
                model_alias="hidden-internal:8b",
                context_size=4096,
                capabilities=None,
                url="http://127.0.0.1:9999",
                api_key="k",
                served_model_name=None,
                supported_endpoints=["/v1/chat/completions"],
                backend_type="sglang",
            )

        with (
            patch.object(gateway, "_ensure_session", AsyncMock()),
            patch.object(gateway, "session", MagicMock(post=ok_post), create=True),
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team", ("hidden-internal:8b",))],
            ),
            patch(
                "app.redis_state.registry_store.get_registry",
                new=AsyncMock(return_value=registry),
            ),
            patch(
                "app.gateway.OpenAIGateway._find_instance_or_retry",
                side_effect=fake_find,
            ),
            patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
            patch.object(gateway, "_emit_success", AsyncMock()),
            patch("app.gateway.host_db.get_host", AsyncMock(return_value=None)),
            patch.object(gateway, "_routing_context", return_value=null_cm),
            patch(
                "app.gateway.health_store.mark_healthy", AsyncMock(return_value=True)
            ),
            patch("app.gateway.health_store.mark_failed", AsyncMock(return_value=None)),
            patch(
                "app.gateway.routing_store.get_host_active", AsyncMock(return_value=0)
            ),
            patch("app.gateway.routing_store.get_weight", AsyncMock(return_value=0.0)),
            patch("app.gateway.settings.route_max_attempts", 1),
        ):
            try:
                await gateway.route_request(
                    "team",
                    "/v1/chat/completions",
                    {"model": "team"},
                    model_patterns=["team*"],
                )
            except ValueError:
                pass  # the stubbed POST raises; routing is expected to fail
        assert captured["patterns"] is None

    @pytest.mark.anyio
    async def test_target_vanished_midflight_falls_to_next(self, gateway):
        """Target 1 resolves pre-flight but has no instance at selection time
        (registry refresh, host restart): the request must fail over to the
        next target, not 404 (Commander's failover question)."""
        registry = {
            "a-first:8b": [],
            "b-second:8b": [_inst()],
        }
        tried = []
        ok_resp = MagicMock()
        ok_resp.status = 200
        ok_resp.json = AsyncMock(return_value={"ok": True})

        class _Ctx:
            def __init__(self, resp):
                self._resp = resp

            async def __aenter__(self):
                return self._resp

            async def __aexit__(self, *exc):
                return False

        posted = {}

        def ok_post(_url, **kwargs):
            posted.update(kwargs.get("json") or {})
            return _Ctx(ok_resp)

        async def fake_find(
            model, fe, attempted, retry, patterns, contract_filter=None
        ):
            tried.append(model)
            if model == "a-first:8b":
                return None  # target vanished mid-flight
            return SimpleNamespace(
                host_id="h1",
                instance_id="i-1",
                model_alias="b-second:8b",
                context_size=4096,
                capabilities=None,
                url="http://127.0.0.1:9999",
                api_key="k",
                served_model_name=None,
                supported_endpoints=["/v1/chat/completions"],
                backend_type="sglang",
            )

        null_cm = AsyncMock()
        null_cm.__aenter__ = AsyncMock(return_value=None)
        null_cm.__aexit__ = AsyncMock(return_value=False)

        with (
            patch.object(gateway, "_ensure_session", AsyncMock()),
            patch.object(gateway, "session", MagicMock(post=ok_post)),
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team", ("a-first:8b", "b-second:8b"))],
            ),
            patch(
                "app.redis_state.registry_store.get_registry",
                new=AsyncMock(return_value=registry),
            ),
            patch(
                "app.gateway.OpenAIGateway._find_instance_or_retry",
                side_effect=fake_find,
            ),
            patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
            patch.object(
                gateway, "_emit_success", AsyncMock(return_value={"ok": True})
            ),
            patch("app.gateway.host_db.get_host", AsyncMock(return_value=None)),
            patch.object(gateway, "_routing_context", return_value=null_cm),
            patch(
                "app.gateway.health_store.mark_healthy", AsyncMock(return_value=True)
            ),
            patch("app.gateway.health_store.mark_failed", AsyncMock(return_value=None)),
            patch(
                "app.gateway.routing_store.get_host_active", AsyncMock(return_value=0)
            ),
            patch("app.gateway.routing_store.get_weight", AsyncMock(return_value=0.0)),
        ):
            result = await gateway.route_request(
                "team",
                "/v1/chat/completions",
                {"model": "team"},
            )

        assert tried == ["a-first:8b", "b-second:8b"]
        assert result == {"ok": True}
        # Failover must not resurrect the virtual name on the wire: the body
        # goes out under the alias of the instance that actually served it.
        assert posted["model"] == "b-second:8b"

    @pytest.mark.anyio
    async def test_all_targets_vanished_midflight_raises_unavailable(self, gateway):
        """Every target gone by selection time: 503 with per-target reasons,
        not a 404 model_not_found."""

        async def fake_find(
            model, fe, attempted, retry, patterns, contract_filter=None
        ):
            return None

        with (
            patch.object(gateway, "_ensure_session", AsyncMock()),
            patch.object(gateway, "session", MagicMock()),
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team", ("dead:8b", "gone:8b"))],
            ),
            patch(
                "app.redis_state.registry_store.get_registry",
                new=AsyncMock(return_value={}),
            ),
            patch(
                "app.gateway.OpenAIGateway._find_instance_or_retry",
                side_effect=fake_find,
            ),
            patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
            patch.object(gateway, "_emit_error", AsyncMock()),
            pytest.raises(VirtualModelUnavailableError) as excinfo,
        ):
            await gateway.route_request(
                "team",
                "/v1/chat/completions",
                {"model": "team"},
            )

        assert set(excinfo.value.reasons) == {"dead:8b", "gone:8b"}

    @pytest.mark.anyio
    async def test_a_504_from_an_earlier_target_does_not_outlive_it(self, gateway):
        """Target 1 answers a retryable 504, target 2 refuses the connection:
        the client must get the connection failure, not the abandoned target's
        stale 504 (Commander's failover report)."""
        registry = {
            "a-first:8b": [_inst()],
            "b-second:8b": [_inst()],
        }
        body = b'{"error": {"message": "upstream timeout"}}'

        class _Resp:
            status = 504

            def __init__(self):
                self.headers = {"Content-Type": "application/json"}

            async def text(self):
                return body.decode()

        class _Ctx:
            def __init__(self, resp):
                self._resp = resp

            async def __aenter__(self):
                return self._resp

            async def __aexit__(self, *exc):
                return False

        posted: list[str] = []

        def post(url, **_kwargs):
            posted.append(url)
            if "a-first" in url:
                return _Ctx(_Resp())
            raise aiohttp.ClientConnectionError("second target refused the connection")

        async def fake_find(
            model, fe, attempted, retry, patterns, contract_filter=None
        ):
            return SimpleNamespace(
                host_id=f"h-{model}",
                instance_id=f"i-{model}",
                model_alias=model,
                context_size=4096,
                capabilities=None,
                url=f"http://{model.replace(':', '-')}:9999",
                api_key=f"key-{model}",
                served_model_name=None,
                supported_endpoints=["/v1/chat/completions"],
                backend_type="sglang",
            )

        null_cm = AsyncMock()
        null_cm.__aenter__ = AsyncMock(return_value=None)
        null_cm.__aexit__ = AsyncMock(return_value=False)

        with (
            patch.object(gateway, "_ensure_session", AsyncMock()),
            patch.object(gateway, "session", MagicMock(post=post)),
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team", ("a-first:8b", "b-second:8b"))],
            ),
            patch(
                "app.redis_state.registry_store.get_registry",
                new=AsyncMock(return_value=registry),
            ),
            patch(
                "app.gateway.OpenAIGateway._find_instance_or_retry",
                side_effect=fake_find,
            ),
            patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
            patch.object(gateway, "_emit_error", AsyncMock()),
            patch("app.gateway.host_db.get_host", AsyncMock(return_value=None)),
            patch.object(gateway, "_routing_context", return_value=null_cm),
            patch(
                "app.gateway.health_store.mark_healthy", AsyncMock(return_value=True)
            ),
            patch("app.gateway.health_store.mark_failed", AsyncMock(return_value=None)),
            patch(
                "app.gateway.routing_store.get_host_active", AsyncMock(return_value=0)
            ),
            patch("app.gateway.routing_store.get_weight", AsyncMock(return_value=0.0)),
            patch("app.gateway.settings.route_max_attempts", 1),
            pytest.raises(ValueError) as excinfo,
        ):
            await gateway.route_request(
                "team",
                "/v1/chat/completions",
                {"model": "team"},
            )

        assert posted, "both targets must have been attempted"
        # The stale 504 of a-first must not be relayed once b-second was the
        # last target tried; its connection error is the answer.
        assert not isinstance(excinfo.value, UpstreamServiceError)
        assert "b-second:8b" in str(excinfo.value)

    @pytest.mark.anyio
    async def test_every_target_and_attempt_start_re_stamps_the_deadline(self, gateway):
        """The static ceiling covers one segment; a virtual request walks several
        targets with several attempts each. Every attempt start emits
        ``request_routed`` and every retry ``request_reroute`` — the two events
        the registry choke point re-stamps the deadline on — so replaying them
        pins the dynamic cover for the whole itinerary."""
        registry = {
            "a-first:8b": [_inst()],
            "b-second:8b": [_inst()],
        }

        class _Resp:
            status = 504

            def __init__(self):
                self.headers = {"Content-Type": "application/json"}

            async def text(self):
                return '{"error": {"message": "upstream timeout"}}'

        class _Ctx:
            def __init__(self, resp):
                self._resp = resp

            async def __aenter__(self):
                return self._resp

            async def __aexit__(self, *exc):
                return False

        def post(url, **_kwargs):
            if "a-first" in url:
                return _Ctx(_Resp())
            raise aiohttp.ClientConnectionError("second target refused the connection")

        async def fake_find(
            model, fe, attempted, retry, patterns, contract_filter=None
        ):
            return SimpleNamespace(
                host_id=f"h-{model}",
                instance_id=f"i-{model}",
                model_alias=model,
                context_size=4096,
                capabilities=None,
                url=f"http://{model.replace(':', '-')}:9999",
                api_key=f"key-{model}",
                served_model_name=None,
                supported_endpoints=["/v1/chat/completions"],
                backend_type="sglang",
            )

        null_cm = AsyncMock()
        null_cm.__aenter__ = AsyncMock(return_value=None)
        null_cm.__aexit__ = AsyncMock(return_value=False)

        emitted: list[tuple[str, dict]] = []

        async def capture(event, **_kwargs):
            emitted.append((event["type"], dict(event["data"])))

        with (
            patch.object(gateway, "_ensure_session", AsyncMock()),
            patch.object(gateway, "session", MagicMock(post=post)),
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team", ("a-first:8b", "b-second:8b"))],
            ),
            patch(
                "app.redis_state.registry_store.get_registry",
                new=AsyncMock(return_value=registry),
            ),
            patch(
                "app.gateway.OpenAIGateway._find_instance_or_retry",
                side_effect=fake_find,
            ),
            patch.object(gateway, "_broadcast_routing_event", capture),
            patch.object(gateway, "_emit_error", AsyncMock()),
            patch("app.gateway.host_db.get_host", AsyncMock(return_value=None)),
            patch.object(gateway, "_routing_context", return_value=null_cm),
            patch(
                "app.gateway.health_store.mark_healthy", AsyncMock(return_value=True)
            ),
            patch("app.gateway.health_store.mark_failed", AsyncMock(return_value=None)),
            patch(
                "app.gateway.routing_store.get_host_active", AsyncMock(return_value=0)
            ),
            patch("app.gateway.routing_store.get_weight", AsyncMock(return_value=0.0)),
            patch("app.gateway.settings.route_max_attempts", 2),
            pytest.raises(ValueError),
        ):
            await gateway.route_request(
                "team",
                "/v1/chat/completions",
                {"model": "team"},
            )

        segments = [
            (event_type, data)
            for event_type, data in emitted
            if event_type
            in (WSMessageType.REQUEST_ROUTED, WSMessageType.REQUEST_REROUTE)
        ]
        # Two attempts on each target, each preceded by its routed event; a
        # reroute follows every failed attempt, including the last one before
        # the itinerary advances. Every one of these is a re-stamp point.
        assert [
            (event_type, data["model"], data["attempt"])
            for event_type, data in segments
        ] == [
            (WSMessageType.REQUEST_ROUTED, "a-first:8b", 1),
            (WSMessageType.REQUEST_REROUTE, "a-first:8b", 1),
            (WSMessageType.REQUEST_ROUTED, "a-first:8b", 2),
            (WSMessageType.REQUEST_REROUTE, "a-first:8b", 2),
            (WSMessageType.REQUEST_ROUTED, "b-second:8b", 1),
            (WSMessageType.REQUEST_REROUTE, "b-second:8b", 1),
            (WSMessageType.REQUEST_ROUTED, "b-second:8b", 2),
            (WSMessageType.REQUEST_REROUTE, "b-second:8b", 2),
        ]

        updates: list[dict] = []

        async def record_update(request_id, **kwargs):
            updates.append(kwargs)
            return {"request_id": request_id}

        with (
            patch("app.gateway.routing_store.update_request", record_update),
            patch.object(OpenAIGateway, "_schedule_concurrency_emit", MagicMock()),
        ):
            for event_type, data in segments:
                await gateway._update_active_registry(event_type, data)

        now = datetime.now(timezone.utc)
        assert len(updates) == len(segments)
        for kwargs in updates:
            deadline = kwargs.get("deadline")
            assert deadline
            assert datetime.fromisoformat(deadline) > now

        for request_id in {data["request_id"] for _event, data in segments}:
            gateway._stop_request_heartbeat(request_id)

    @pytest.mark.anyio
    async def test_route_request_sends_the_resolved_name(self, gateway):
        """The virtual name is a routing name only: vLLM serves its alias
        verbatim, so a body still carrying ``team`` would 404 at the
        instance (Commander's report on the vLLM intent)."""
        registry = {"resolved:8b": [_inst()]}
        posted = {}

        ok_resp = MagicMock()
        ok_resp.status = 200
        ok_resp.json = AsyncMock(return_value={"ok": True})

        class _Ctx:
            def __init__(self, resp):
                self._resp = resp

            async def __aenter__(self):
                return self._resp

            async def __aexit__(self, *exc):
                return False

        def ok_post(_url, **kwargs):
            posted.update(kwargs.get("json") or {})
            return _Ctx(ok_resp)

        async def fake_find(
            model, fe, attempted, retry, patterns, contract_filter=None
        ):
            return SimpleNamespace(
                host_id="h1",
                instance_id="i-1",
                model_alias="resolved:8b",
                context_size=4096,
                capabilities=None,
                url="http://127.0.0.1:9999",
                api_key="k",
                served_model_name="resolved:8b",
                supported_endpoints=["/v1/chat/completions"],
                backend_type="vllm",
            )

        null_cm = AsyncMock()
        null_cm.__aenter__ = AsyncMock(return_value=None)
        null_cm.__aexit__ = AsyncMock(return_value=False)

        with (
            patch.object(gateway, "_ensure_session", AsyncMock()),
            patch.object(gateway, "session", MagicMock(post=ok_post)),
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=[_vm("team", ("resolved:8b",))],
            ),
            patch(
                "app.redis_state.registry_store.get_registry",
                new=AsyncMock(return_value=registry),
            ),
            patch(
                "app.gateway.OpenAIGateway._find_instance_or_retry",
                side_effect=fake_find,
            ),
            patch.object(gateway, "_broadcast_routing_event", AsyncMock()),
            patch.object(gateway, "_emit_success", AsyncMock()),
            patch("app.gateway.host_db.get_host", AsyncMock(return_value=None)),
            patch.object(gateway, "_routing_context", return_value=null_cm),
            patch(
                "app.gateway.health_store.mark_healthy", AsyncMock(return_value=True)
            ),
            patch("app.gateway.health_store.mark_failed", AsyncMock(return_value=None)),
            patch(
                "app.gateway.routing_store.get_host_active", AsyncMock(return_value=0)
            ),
            patch("app.gateway.routing_store.get_weight", AsyncMock(return_value=0.0)),
            patch("app.gateway.settings.route_max_attempts", 1),
        ):
            await gateway.route_request(
                "team",
                "/v1/chat/completions",
                {"model": "team"},
            )

        assert posted["model"] == "resolved:8b"


class TestVirtualModelsEntries:
    @pytest.mark.anyio
    async def test_appended_to_both_arrays(self, gateway):
        result = {"models": [], "data": []}
        vm = _vm("team", ("a:8b",), VirtualModelContract(context_size=200_000))
        with patch(
            "app.services.virtual_model_cache.virtual_model_cache.get_all",
            return_value=[vm],
        ):
            await gateway._append_virtual_entries(result, None)
        assert result["data"][0]["id"] == "team"
        assert result["data"][0]["max_model_len"] == 200_000
        assert result["data"][0]["owned_by"] == "solar-virtual"
        assert result["models"][0]["name"] == "team"
        assert result["models"][0]["description"] == ""
        assert result["models"][0]["release_date"] == ""

    @pytest.mark.anyio
    async def test_undeclared_contract_fields_omitted(self, gateway):
        result = {"models": [], "data": []}
        with patch(
            "app.services.virtual_model_cache.virtual_model_cache.get_all",
            return_value=[_vm("plain", ("a:8b",))],
        ):
            await gateway._append_virtual_entries(result, None)
        assert "max_model_len" not in result["data"][0]
        assert "capabilities" not in result["data"][0]

    @pytest.mark.anyio
    async def test_pattern_filtering(self, gateway):
        result = {"models": [], "data": []}
        vms = [_vm("team", ("a:8b",)), _vm("other", ("b:8b",))]
        with patch(
            "app.services.virtual_model_cache.virtual_model_cache.get_all",
            return_value=vms,
        ):
            await gateway._append_virtual_entries(result, ["team*"])
        assert [m["id"] for m in result["data"]] == ["team"]

    @pytest.mark.anyio
    async def test_cache_miss_loads_from_db(self, gateway):
        """Cache miss must populate from the DB, not silently skip (S-060 review)."""
        from app.services.virtual_model_cache import virtual_model_cache

        result = {"models": [], "data": []}
        with (
            patch(
                "app.services.virtual_model_cache.virtual_model_cache.get_all",
                return_value=None,
            ),
            patch(
                "app.database.virtual_models.virtual_model_db.list_all",
                new=AsyncMock(return_value=[_vm("team", ("a:8b",))]),
            ),
        ):
            await gateway._append_virtual_entries(result, None)
        assert [m["id"] for m in result["data"]] == ["team"]
        virtual_model_cache.invalidate()


class TestContractFilter:
    """The load balancer itself must honor the contract (S-060 review, major #1)."""

    @staticmethod
    def _routable(ctx, caps=None):

        return SimpleNamespace(
            context_size=ctx,
            capabilities=caps,
            host_id="h1",
            instance_id=f"i-{ctx}",
            model_alias="mixed:8b",
            supported_endpoints=["/v1/chat/completions"],
        )

    @pytest.mark.anyio
    async def test_get_next_instance_skips_violating_instance(self, gateway):
        registry = {
            "mixed:8b": [
                self._routable(ctx=131_072),  # violates the 200K contract
                self._routable(ctx=1_048_576),  # satisfies it
            ]
        }
        contract = VirtualModelContract(context_size=200_000)
        with (
            patch(
                "app.redis_state.registry_store.get_registry",
                new=AsyncMock(return_value=registry),
            ),
            patch(
                "app.gateway.OpenAIGateway._resolve_model_name",
                return_value="mixed:8b",
            ),
            patch(
                "app.redis_state.health_store.is_healthy",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "app.redis_state.routing_store.get_host_active",
                new=AsyncMock(return_value=0),
            ),
            patch(
                "app.redis_state.routing_store.get_weight",
                new=AsyncMock(return_value=0.0),
            ),
            patch(
                "app.gateway.OpenAIGateway._get_host_name",
                new=AsyncMock(return_value="h1"),
            ),
        ):
            instance = await gateway._get_next_instance(
                "mixed:8b", contract_filter=contract
            )
        assert instance is not None
        assert instance.context_size == 1_048_576

    @pytest.mark.anyio
    async def test_get_next_instance_none_when_all_violate(self, gateway):
        registry = {"small:8b": [self._routable(ctx=131_072)]}
        contract = VirtualModelContract(context_size=200_000)
        with (
            patch(
                "app.redis_state.registry_store.get_registry",
                new=AsyncMock(return_value=registry),
            ),
            patch(
                "app.gateway.OpenAIGateway._resolve_model_name",
                return_value="small:8b",
            ),
        ):
            instance = await gateway._get_next_instance(
                "small:8b", contract_filter=contract
            )
        assert instance is None

    @pytest.mark.anyio
    async def test_get_next_instance_unfiltered_without_contract(self, gateway):
        """Plain (non-virtual) routing is untouched by the filter."""
        registry = {"any:8b": [self._routable(ctx=131_072)]}
        with (
            patch(
                "app.redis_state.registry_store.get_registry",
                new=AsyncMock(return_value=registry),
            ),
            patch(
                "app.gateway.OpenAIGateway._resolve_model_name",
                return_value="any:8b",
            ),
            patch(
                "app.redis_state.health_store.is_healthy",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "app.redis_state.routing_store.get_host_active",
                new=AsyncMock(return_value=0),
            ),
            patch(
                "app.redis_state.routing_store.get_weight",
                new=AsyncMock(return_value=0.0),
            ),
            patch(
                "app.gateway.OpenAIGateway._get_host_name",
                new=AsyncMock(return_value="h1"),
            ),
        ):
            instance = await gateway._get_next_instance("any:8b")
        assert instance is not None


class TestUnavailableError:
    def test_is_value_error(self):
        exc = VirtualModelUnavailableError("team", {"a:8b": "unavailable"})
        assert isinstance(exc, ValueError)
        assert "team" in str(exc)
        assert exc.reasons == {"a:8b": "unavailable"}


class TestSafestreamPayload:
    """Exhausted virtuals keep their structured reasons in the SSE relay."""

    @pytest.mark.anyio
    async def test_stream_payload_carries_code_and_targets(self):
        import json as jsonlib

        from app.routes.openai import _safe_stream

        captured = []

        class _FakeStream:
            def __init__(self):
                self._done = False

            def __aiter__(self):
                return self

            async def __anext__(self):
                if self._done:
                    raise StopAsyncIteration
                self._done = True
                raise VirtualModelUnavailableError(
                    "team", {"a:8b": "unavailable", "b:8b": "contract_violation: x"}
                )

            async def aclose(self):
                return None

        with patch(
            "app.routes.openai.gateway.stream_request",
            return_value=_FakeStream(),
        ):
            gen = _safe_stream("team", "/v1/chat/completions", {}, "ip", None, None)
            async for chunk in gen.body_iterator:
                captured.append(chunk)

        payload = jsonlib.loads(captured[0].decode().removeprefix("data: ").strip())
        assert payload["code"] == "virtual_model_unavailable"
        assert payload["targets"]["a:8b"] == "unavailable"
        assert "team" in payload["error"]
