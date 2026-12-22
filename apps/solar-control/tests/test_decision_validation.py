"""Tests for the decision-model backend contract in solar-control."""

from app.validation import (
    BACKEND_FIELD_OWNERS,
    VALID_BACKEND_TYPES,
    _validate_backend_field_ownership,
    validate_intent_create,
)


def _hf_intent(**backend):
    return {
        "alias": "decision:demo",
        "model_source": "huggingface://org/decision-model",
        "backend": {"backend_type": "huggingface_decision", **backend},
    }


def test_huggingface_decision_is_a_valid_backend_type():
    assert "huggingface_decision" in VALID_BACKEND_TYPES


def test_huggingface_decision_owns_the_hf_fields_and_decision_config():
    assert BACKEND_FIELD_OWNERS["huggingface_decision"] == frozenset(
        {"device", "dtype", "trust_remote_code", "decision_config"}
    )


def test_decision_fields_are_accepted_on_huggingface_decision():
    errors = validate_intent_create(
        _hf_intent(
            device="cuda",
            dtype="bfloat16",
            trust_remote_code=True,
            decision_config="decision.json",
        )
    )
    assert errors == []


def test_a_valid_device_is_accepted_on_a_huggingface_decision_intent():
    assert validate_intent_create(_hf_intent(device="cuda")) == []


def test_decision_config_is_rejected_on_other_backends():
    errors = _validate_backend_field_ownership(
        {"backend_type": "huggingface_causal", "decision_config": "decision.json"}
    )
    assert errors and errors[0]["field"] == "backend.decision_config"


def test_huggingface_decision_has_no_max_length():
    errors = _validate_backend_field_ownership(
        {"backend_type": "huggingface_decision", "max_length": 128}
    )
    assert [e["field"] for e in errors] == ["backend.max_length"]


def test_a_minimal_huggingface_decision_intent_is_accepted():
    assert validate_intent_create(_hf_intent(decision_config="decision.json")) == []


def test_device_on_a_huggingface_decision_intent_must_be_a_known_value():
    errors = validate_intent_create(_hf_intent(device="tpu"))
    assert [e["field"] for e in errors] == ["backend.device"]


def test_mmproj_is_allowed_on_a_llamacpp_decision_model():
    data = {
        "alias": "decision:gguf",
        "model_source": "repo://org/decision:v1",
        "backend": {
            "backend_type": "llamacpp",
            "model_type": "decision",
            "mmproj": "mmproj-BF16.gguf",
        },
    }
    assert validate_intent_create(data) == []


def test_mmproj_is_still_rejected_on_non_vision_model_types():
    for model_type in ("embedding", "reranker"):
        data = {
            "alias": "t",
            "model_source": "repo://org/model:v1",
            "backend": {
                "backend_type": "llamacpp",
                "model_type": model_type,
                "mmproj": "mmproj-BF16.gguf",
            },
        }
        errors = validate_intent_create(data)
        mmproj = [e for e in errors if e["field"] == "backend.mmproj"]
        assert len(mmproj) == 1, model_type
        assert model_type in mmproj[0]["message"]
