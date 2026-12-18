"""The decision mode: command shape, endpoint lists and runner selection."""

import sys
from types import SimpleNamespace

import pytest

from solar_host.backends.huggingface import HuggingFaceRunner
from solar_host.backends.llamacpp import LlamaCppRunner
from solar_host.config import config_manager
from solar_host.models.base import InstanceStatus
from solar_host.models.huggingface import (
    HuggingFaceCausalConfig,
    HuggingFaceDecisionConfig,
)
from solar_host.models.llamacpp import LlamaCppConfig
from solar_host.process_manager import get_runner_for_config, process_manager


def _hf_instance(**overrides):
    config = HuggingFaceDecisionConfig(
        **{
            "model_id": "/models/decision",
            "alias": "decision:typesafe",
            "device": "cuda",
            "dtype": "bfloat16",
            **overrides,
        }
    )
    return SimpleNamespace(config=config, port=3602, id="inst-1")


def _llamacpp_command(**overrides):
    config = LlamaCppConfig(
        model="/models/decision.gguf", alias="decision:gguf", **overrides
    )
    return LlamaCppRunner().build_command(
        SimpleNamespace(config=config, port=8080, id="inst-1")
    )


@pytest.fixture(autouse=True)
def _deps(monkeypatch):
    monkeypatch.setattr(
        "solar_host.backends.huggingface.HuggingFaceRunner.check_dependencies",
        staticmethod(lambda: None),
    )


def test_the_decision_mode_uses_the_decision_model_type():
    cmd = HuggingFaceRunner().build_command(_hf_instance())

    assert cmd[:3] == [sys.executable, "-m", "solar_host.servers.hf_server"]
    assert cmd[cmd.index("--model-type") + 1] == "decision"
    assert cmd[cmd.index("--model-id") + 1] == "/models/decision"
    assert cmd[cmd.index("--alias") + 1] == "decision:typesafe"
    assert cmd[cmd.index("--port") + 1] == "3602"
    assert cmd[cmd.index("--device") + 1] == "cuda"
    assert cmd[cmd.index("--dtype") + 1] == "bfloat16"


def test_the_decision_mode_passes_decision_config_when_set():
    cmd = HuggingFaceRunner().build_command(
        _hf_instance(decision_config="/models/decision/decision.json")
    )

    assert cmd[cmd.index("--decision-config") + 1] == "/models/decision/decision.json"


def test_the_decision_mode_strips_decision_config_path():
    cmd = HuggingFaceRunner().build_command(
        _hf_instance(decision_config="  /models/decision/decision.json  ")
    )

    assert cmd[cmd.index("--decision-config") + 1] == "/models/decision/decision.json"


def test_the_decision_mode_resolves_a_relative_decision_config(tmp_path):
    (tmp_path / "decision.json").write_text("{}", encoding="utf-8")

    cmd = HuggingFaceRunner().build_command(
        _hf_instance(model_id=str(tmp_path), decision_config="decision.json")
    )

    assert cmd[cmd.index("--decision-config") + 1] == str(
        (tmp_path / "decision.json").resolve()
    )


def test_the_decision_mode_promotes_only_in_dir_relative_decision_configs(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    inside = model_dir / "decision.json"
    inside.write_text("{}", encoding="utf-8")
    (tmp_path / "outside.json").write_text("{}", encoding="utf-8")

    inside_cmd = HuggingFaceRunner().build_command(
        _hf_instance(model_id=str(model_dir), decision_config="decision.json")
    )
    escaping_cmd = HuggingFaceRunner().build_command(
        _hf_instance(model_id=str(model_dir), decision_config="../outside.json")
    )

    assert inside_cmd[inside_cmd.index("--decision-config") + 1] == str(
        inside.resolve()
    )
    assert (
        escaping_cmd[escaping_cmd.index("--decision-config") + 1] == "../outside.json"
    )


@pytest.mark.parametrize("blank", ["", "   "])
def test_the_decision_mode_omits_blank_decision_config(blank):
    cmd = HuggingFaceRunner().build_command(_hf_instance(decision_config=blank))

    assert "--decision-config" not in cmd


def test_the_decision_mode_omits_decision_config_when_unset():
    cmd = HuggingFaceRunner().build_command(_hf_instance())

    assert "--decision-config" not in cmd


def test_the_decision_mode_omits_the_causal_only_flags():
    cmd = HuggingFaceRunner().build_command(_hf_instance())

    assert "--max-length" not in cmd
    assert "--use-flash-attention" not in cmd


def test_the_causal_mode_keeps_its_generation_flags():
    config = HuggingFaceCausalConfig(
        model_id="/models/llm",
        alias="llm:demo",
        max_length=8192,
        use_flash_attention=True,
    )
    cmd = HuggingFaceRunner().build_command(
        SimpleNamespace(config=config, port=3603, id="inst-2")
    )

    assert cmd[cmd.index("--model-type") + 1] == "causal"
    assert cmd[cmd.index("--max-length") + 1] == "8192"
    assert "--use-flash-attention" in cmd


def test_the_decision_mode_keeps_trust_remote_code():
    cmd = HuggingFaceRunner().build_command(_hf_instance(trust_remote_code=True))

    assert "--trust-remote-code" in cmd


@pytest.mark.parametrize(
    "method_name",
    ["get_supported_endpoints_for_type", "get_supported_endpoints_for_model_type"],
)
def test_the_decision_endpoint_list_is_the_systemone_set(method_name):
    endpoints = getattr(HuggingFaceRunner(), method_name)("huggingface_decision")

    assert endpoints == ["/v1/systemone", "/v1/models", "/health"]


def test_the_llamacpp_decision_command_has_no_model_type_flag():
    cmd = _llamacpp_command(model_type="decision")

    assert "--embedding" not in cmd
    assert "--rerank" not in cmd
    assert "--spec-type" not in cmd


def test_the_llamacpp_decision_ignores_speculative_flags():
    cmd = _llamacpp_command(
        model_type="decision", spec_type="draft-mtp", spec_draft_n_max=2
    )

    assert "--spec-type" not in cmd
    assert "--spec-draft-n-max" not in cmd


def test_the_llamacpp_decision_command_passes_the_projector():
    cmd = _llamacpp_command(
        model_type="decision", mmproj="/models/decision-mmproj.gguf"
    )

    assert cmd[cmd.index("--mmproj") + 1] == "/models/decision-mmproj.gguf"


def test_the_llamacpp_decision_ignores_pooling():
    cmd = _llamacpp_command(model_type="decision", pooling="mean")

    assert "--pooling" not in cmd


def test_the_llamacpp_decision_endpoint_list_is_the_systemone_set():
    endpoints = LlamaCppRunner().get_supported_endpoints_for_model_type("decision")

    assert endpoints == ["/v1/systemone", "/v1/models"]


@pytest.mark.parametrize(
    ("model_type", "expected"),
    [
        ("llm", ["/v1/chat/completions", "/v1/completions", "/v1/models"]),
        ("embedding", ["/v1/embeddings", "/v1/models"]),
        ("reranker", ["/v1/rerank", "/v1/models"]),
    ],
)
def test_the_llamacpp_other_endpoint_lists_are_unchanged(model_type, expected):
    endpoints = LlamaCppRunner().get_supported_endpoints_for_model_type(model_type)

    assert endpoints == expected


def test_the_decision_configs_select_the_expected_runners():
    hf_config = HuggingFaceDecisionConfig(
        model_id="/models/decision", alias="decision:demo"
    )
    gguf_config = LlamaCppConfig(
        model="/models/decision.gguf", alias="decision:gguf", model_type="decision"
    )

    assert isinstance(get_runner_for_config(hf_config), HuggingFaceRunner)
    assert isinstance(get_runner_for_config(gguf_config), LlamaCppRunner)


def test_create_instance_assigns_the_decision_endpoint_sets():
    hf = process_manager.create_instance(
        HuggingFaceDecisionConfig(model_id="/models/decision", alias="decision:hf")
    )
    gguf = process_manager.create_instance(
        LlamaCppConfig(
            model="/models/decision.gguf",
            alias="decision:gguf",
            model_type="decision",
        )
    )

    assert hf.supported_endpoints == ["/v1/systemone", "/v1/models", "/health"]
    assert gguf.supported_endpoints == ["/v1/systemone", "/v1/models"]


@pytest.mark.anyio
async def test_start_path_assigns_the_decision_endpoints(monkeypatch):
    instance = process_manager.create_instance(
        HuggingFaceDecisionConfig(model_id="/models/decision", alias="decision:start")
    )

    def _fail_spawn(*args, **kwargs):
        raise RuntimeError("spawn probe")

    monkeypatch.setattr("solar_host.process_manager.subprocess.Popen", _fail_spawn)

    await process_manager._try_start_instance(instance.id, attempt=0)

    stored = config_manager.get_instance(instance.id)
    assert stored is not None
    assert stored.status == InstanceStatus.FAILED
    assert stored.supported_endpoints == ["/v1/systemone", "/v1/models", "/health"]
