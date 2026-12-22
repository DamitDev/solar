"""Tests for the decision-model configuration models and capabilities."""

import logging

import pytest
from pydantic import TypeAdapter

from solar_host.config import parse_instance_config
from solar_host.models import InstanceConfig
from solar_host.models.capabilities import capabilities_for_config
from solar_host.models.huggingface import HuggingFaceDecisionConfig
from solar_host.models.llamacpp import LlamaCppConfig


def test_huggingface_decision_config_constructs_from_a_dict():
    config = HuggingFaceDecisionConfig(
        model_id="/models/decision", alias="decision:demo"
    )
    assert config.backend_type == "huggingface_decision"
    assert config.device == "auto"
    assert config.dtype == "auto"
    assert config.trust_remote_code is False
    assert config.decision_config is None
    assert config.host == "0.0.0.0"
    assert config.port is None


def test_huggingface_decision_requires_a_model_or_source():
    with pytest.raises(ValueError):
        HuggingFaceDecisionConfig(alias="decision:demo")


def test_huggingface_decision_accepts_its_own_fields():
    config = HuggingFaceDecisionConfig(
        model_id="/models/decision",
        alias="decision:demo",
        decision_config="/models/decision/decision.json",
        device="cuda",
        dtype="bfloat16",
        trust_remote_code=True,
    )
    assert config.decision_config == "/models/decision/decision.json"
    assert config.device == "cuda"
    assert config.dtype == "bfloat16"
    assert config.trust_remote_code is True


def test_huggingface_decision_strips_api_key():
    data = {"model_id": "/models/decision", "alias": "d", "api_key": "leak"}
    config = HuggingFaceDecisionConfig.model_validate(data)
    # The before-validator pops the key from the input mapping; without it the
    # default extra="ignore" would still hide the key from model_dump().
    assert "api_key" not in data
    assert "api_key" not in config.model_dump()


def test_parse_instance_config_round_trips_huggingface_decision():
    config = HuggingFaceDecisionConfig(
        model_id="/models/decision",
        alias="decision:demo",
        decision_config="/models/decision/decision.json",
        device="cuda",
        dtype="bfloat16",
        trust_remote_code=True,
    )
    dump = config.model_dump()
    parsed = parse_instance_config(dump)
    assert isinstance(parsed, HuggingFaceDecisionConfig)
    assert parsed.decision_config == "/models/decision/decision.json"
    assert parsed.device == "cuda"
    assert parsed.dtype == "bfloat16"
    assert parsed.trust_remote_code is True

    # The discriminated union must also resolve the backend_type to this config.
    union_parsed = TypeAdapter(InstanceConfig).validate_python(dump)
    assert isinstance(union_parsed, HuggingFaceDecisionConfig)
    assert union_parsed.decision_config == "/models/decision/decision.json"


def test_model_source_sets_model_id_for_huggingface_decision(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "solar_host.config.resolve_model_source", lambda source: str(tmp_path)
    )
    parsed = parse_instance_config(
        {
            "backend_type": "huggingface_decision",
            "model_source": "huggingface://org/decision-model",
            "alias": "decision:demo",
        }
    )
    assert isinstance(parsed, HuggingFaceDecisionConfig)
    assert parsed.model_id == str(tmp_path)


def test_relative_decision_config_resolves_inside_the_model_directory(tmp_path):
    (tmp_path / "decision.json").write_text("{}", encoding="utf-8")

    parsed = parse_instance_config(
        {
            "backend_type": "huggingface_decision",
            "model_id": str(tmp_path),
            "alias": "decision:demo",
            "decision_config": "decision.json",
        }
    )

    assert isinstance(parsed, HuggingFaceDecisionConfig)
    assert parsed.decision_config == str((tmp_path / "decision.json").resolve())


def test_missing_relative_decision_config_raises(tmp_path):
    with pytest.raises(ValueError, match="Cannot resolve decision_config"):
        parse_instance_config(
            {
                "backend_type": "huggingface_decision",
                "model_id": str(tmp_path),
                "alias": "decision:demo",
                "decision_config": "missing.json",
            }
        )


def test_relative_decision_config_cannot_escape_the_model_directory(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (tmp_path / "outside.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="stay inside the model directory"):
        parse_instance_config(
            {
                "backend_type": "huggingface_decision",
                "model_id": str(model_dir),
                "alias": "decision:demo",
                "decision_config": "../outside.json",
            }
        )


def test_relative_decision_config_escape_keeps_config_when_not_strict(tmp_path, caplog):
    """A config reload must warn instead of dropping the whole instance."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (tmp_path / "outside.json").write_text("{}", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="solar_host.config"):
        parsed = parse_instance_config(
            {
                "backend_type": "huggingface_decision",
                "model_id": str(model_dir),
                "alias": "decision:demo",
                "decision_config": "../outside.json",
            },
            strict=False,
        )

    assert isinstance(parsed, HuggingFaceDecisionConfig)
    assert parsed.decision_config == "../outside.json"
    assert any(
        "stay inside the model directory" in record.getMessage()
        for record in caplog.records
    )


def test_resolve_relative_decision_config_returns_none_when_outside_or_missing(
    tmp_path,
):
    from solar_host.config import resolve_relative_decision_config

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    inside = model_dir / "decision.json"
    inside.write_text("{}", encoding="utf-8")
    (tmp_path / "outside.json").write_text("{}", encoding="utf-8")

    resolved, reason = resolve_relative_decision_config("decision.json", model_dir)
    assert resolved == inside.resolve()
    assert reason is None

    resolved, reason = resolve_relative_decision_config("../outside.json", model_dir)
    assert resolved is None
    assert "stay inside the model directory" in reason

    resolved, reason = resolve_relative_decision_config("missing.json", model_dir)
    assert resolved is None
    assert "Cannot resolve decision_config" in reason


def test_llamacpp_accepts_the_decision_model_type():
    config = LlamaCppConfig(
        alias="decision:gguf", model="/models/d.gguf", model_type="decision"
    )
    assert config.model_type == "decision"


def test_llamacpp_rejects_an_unknown_model_type():
    with pytest.raises(ValueError):
        LlamaCppConfig(alias="x", model="/m.gguf", model_type="not-a-model-type")


def test_huggingface_decision_reports_the_decision_capability():
    config = HuggingFaceDecisionConfig(model_id="/models/decision", alias="d")
    assert capabilities_for_config(config) == ["decision"]


def test_llamacpp_decision_reports_the_decision_capability():
    config = LlamaCppConfig(
        alias="decision:gguf", model="/m.gguf", model_type="decision"
    )
    assert capabilities_for_config(config) == ["decision"]


def test_llamacpp_decision_with_mmproj_is_multimodal():
    config = LlamaCppConfig(
        alias="decision:gguf",
        model="/m.gguf",
        model_type="decision",
        mmproj="mmproj-BF16.gguf",
    )
    assert capabilities_for_config(config) == ["decision", "multimodal"]


def test_llamacpp_llm_capabilities_are_unchanged():
    with_mmproj = LlamaCppConfig(
        alias="llm", model="/m.gguf", mmproj="mmproj-BF16.gguf"
    )
    assert capabilities_for_config(with_mmproj) == ["completion", "multimodal"]
    plain = LlamaCppConfig(alias="llm", model="/m.gguf")
    assert capabilities_for_config(plain) is None
