"""intent_path: concurrent reconciliation with one gated cold-start pull.

Intent A's first CREATE is held inside the host's blob download for its
model repository. Intent B on the normal fixture model must converge to
ready while A's gate is still closed, proving that one slow pull does not
block other intent changes on the same control replica.
"""

from __future__ import annotations

import uuid

import pytest
from fixtures.constants import FIXTURE_MODEL_DIR, MODEL_SOURCE_URI, harbor_port
from fixtures.helpers import wait_for
from fixtures.intents import create_intent, get_intent, wait_intent_ready
from fixtures.seed import read_test_model_files, register_model_in_data_repo

pytestmark = pytest.mark.intent_path


def _alias(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def _assert_blocked(intent: dict) -> None:
    status = intent["status"]
    assert status["phase"] not in ("ready", "failed")
    assert status["reconcile"] != "failed"
    assert status["ready_replicas"] == 0


async def _register_gated_model(stack, http_data_repo) -> tuple[str, str]:
    name = f"gated-{uuid.uuid4().hex[:8]}"
    version = "v1"
    files = read_test_model_files(FIXTURE_MODEL_DIR)
    harbor_ref = f"127.0.0.1:{harbor_port(stack.harbor_ref)}/supernova/{name}:{version}"
    stack.stub_harbor.register_model(harbor_ref, files)
    await register_model_in_data_repo(
        http_data_repo,
        name=name,
        harbor_ref=harbor_ref,
        version=version,
    )
    return name, f"repo://{name}:{version}"


async def _host_ids(http_control) -> dict[str, str]:
    resp = await http_control.get("/api/hosts")
    assert resp.status_code == 200, resp.text
    return {row["name"]: row["id"] for row in resp.json()}


async def _wait_for_released_action(http_control, gate, intent_id: str) -> None:
    """Let a released CREATE settle before some later failure tears fixtures down."""

    async def settled() -> bool:
        if gate.waiters:
            return False
        intent = await get_intent(http_control, intent_id)
        if intent is None:
            return True
        return intent["status"]["reconcile"] in ("succeeded", "failed")

    await wait_for(
        settled,
        timeout=60.0,
        interval=0.5,
        description=f"intent {intent_id} action to settle after gate release",
    )


async def test_intent_b_converges_while_intent_a_pull_is_gated(
    http_control, http_data_repo, stack, clean_state
):
    """B reaches ready while A is blocked in a host pull; A converges after release."""
    repo_name, gated_source = await _register_gated_model(stack, http_data_repo)
    repo = f"supernova/{repo_name}"
    host_ids = await _host_ids(http_control)
    assert {"host-a", "host-b"} <= set(host_ids)
    gated_alias = _alias("gated")
    normal_alias = _alias("normal")
    intent_a = None
    gate = None

    try:
        with stack.stub_harbor.gate_blob_pulls(repo) as gate:
            intent_a = await create_intent(
                http_control,
                alias=gated_alias,
                model_source=gated_source,
                replicas=1,
                priority="production",
                placement={"host_allow": [host_ids["host-a"]]},
            )
            await wait_for(
                gate.entered.is_set,
                timeout=60.0,
                interval=0.1,
                description=f"gated host pull started for {repo}",
            )
            a_blocked = await get_intent(http_control, intent_a["id"])
            assert a_blocked is not None
            _assert_blocked(a_blocked)

            intent_b = await create_intent(
                http_control,
                alias=normal_alias,
                model_source=MODEL_SOURCE_URI,
                replicas=1,
                priority="production",
                placement={"host_allow": [host_ids["host-b"]]},
            )
            try:
                b_ready = await wait_intent_ready(
                    http_control, intent_b["id"], timeout=180.0
                )
            except AssertionError as exc:
                a_state = await get_intent(http_control, intent_a["id"])
                raise AssertionError(
                    f"intent B did not converge while intent A was pulling; "
                    f"a={a_state}\n{stack.tail()}"
                ) from exc

            assert b_ready["status"]["reconcile"] == "succeeded"
            assert (
                gate.waiters >= 1
            ), "intent A's blob GET must still be parked while B converges"
            a_still_blocked = await get_intent(http_control, intent_a["id"])
            assert a_still_blocked is not None
            _assert_blocked(a_still_blocked)
    except BaseException:
        if intent_a is not None and gate is not None:
            try:
                await _wait_for_released_action(http_control, gate, intent_a["id"])
            except Exception:  # noqa: BLE001, S110
                pass
        raise

    assert intent_a is not None
    a_ready = await wait_intent_ready(http_control, intent_a["id"], timeout=120.0)
    assert a_ready["status"]["reconcile"] == "succeeded"
