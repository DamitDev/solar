"""The HuggingFace decision path: /v1/systemone contract, load branch, capabilities.

The route is exercised directly with a fake pipeline so the HTTP contract
(validation, assets pass-through, usage, error envelopes, log lines) is proven
without downloading a model.
"""

import base64
import logging
import sys
import threading
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch
from fastapi import HTTPException
from pydantic import ValidationError
from transformers.processing_utils import ProcessorMixin

import solar_host.servers.hf_server as hf
from solar_host.backends.huggingface import HuggingFaceRunner
from solar_host.servers.decision_assets import sanitize_decision_error

QUESTIONS = {
    "tone": {
        "type": "choice",
        "instructions": "What is the tone?",
        "criteria": {"calm": "A polite message", "angry": "A hostile message"},
    },
    "urgency": {
        "type": "score",
        "instructions": "How urgent is it?",
        "criteria": ["Can wait", "This week", "Today"],
    },
    "spam": {"type": "noul", "instructions": "Is this spam?"},
}

ANSWERS = {
    "tone": {
        "type": "choice",
        "choice": "calm",
        "confidence": 0.8,
        "probabilities": {"calm": 0.8, "angry": 0.2},
    },
    "urgency": {
        "type": "score",
        "score": 1.2,
        "legend": {"0": "Can wait", "1": "This week", "2": "Today"},
        "confidence": 0.6,
        "probabilities": {"0": 0.1, "1": 0.6, "2": 0.3},
    },
    "spam": {"type": "noul", "noul": 0.1},
}


def _png_bytes(width=512, height=512):
    return (
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\rIHDR"
        + width.to_bytes(4, "big")
        + height.to_bytes(4, "big")
        + b"\x08\x06\x00\x00\x00"
        + b"\x00\x00\x00\x00"
    )


VALID_PNG_B64 = base64.b64encode(_png_bytes()).decode()


class _FakeDecisionPipeline:
    """Records the System One payload and returns canned answers/usage."""

    def __init__(self, answers=None, prompt_lengths=(4, 6, 7), error=None):
        self.answers = ANSWERS if answers is None else answers
        self.prompt_lengths = prompt_lengths
        self.error = error
        self.calls: list[dict] = []
        self.forward_calls: list[object] = []

    def preprocess(self, request):
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        return {
            "prompts": [
                ({"input_ids": torch.zeros((1, length), dtype=torch.long)}, [])
                for length in self.prompt_lengths
            ]
        }

    def forward(self, model_inputs):
        self.forward_calls.append(model_inputs)
        return {"forwarded": True}

    def postprocess(self, model_outputs):
        assert model_outputs == {"forwarded": True}
        return self.answers


@pytest.fixture(autouse=True)
def _state(monkeypatch):
    monkeypatch.setattr(hf.state, "alias", "decision:demo")
    monkeypatch.setattr(hf.state, "model_type", "decision")
    monkeypatch.setattr(hf.state, "model", object())
    monkeypatch.setattr(hf.state, "tokenizer", object())
    monkeypatch.setattr(hf.state, "processor", None)
    monkeypatch.setattr(hf.state, "pipeline", _FakeDecisionPipeline())
    monkeypatch.setattr(hf.state, "decision_config", None)
    monkeypatch.setattr(hf.state, "api_key", "")


def _request(**overrides) -> hf.SystemOneRequest:
    payload = {
        "model": "decision:demo",
        "state": "I was charged twice and want a refund.",
        "questions": QUESTIONS,
        **overrides,
    }
    return hf.SystemOneRequest(**payload)


@pytest.mark.anyio
async def test_a_valid_request_returns_answers_and_prompt_token_usage():
    response = await hf.systemone(_request())

    assert response == {
        "model": "decision:demo",
        "answers": ANSWERS,
        "usage": {"input_tokens": 17, "output_tokens": 0},
    }
    assert hf.state.pipeline.calls == [
        {
            "state": "I was charged twice and want a refund.",
            "questions": QUESTIONS,
            "assets": {},
        }
    ]


@pytest.mark.anyio
async def test_assets_are_validated_and_forwarded_as_safe_data_urls():
    assets = {
        "img-1": {
            "type": "image",
            "format": "png",
            "data_base64": VALID_PNG_B64,
        }
    }
    await hf.systemone(
        _request(state="Is <img-1> a receipt for a refund?", assets=assets)
    )

    assert hf.state.pipeline.calls[0]["assets"] == {
        "img-1": {
            "type": "image",
            "format": "png",
            "data_base64": f"data:image/png;base64,{VALID_PNG_B64}",
        }
    }
    assert hf.state.pipeline.calls[0]["state"] == "Is <img-1> a receipt for a refund?"


@pytest.mark.anyio
async def test_a_wrapped_base64_asset_is_canonicalized_into_a_data_url():
    wrapped = "\r\n".join(
        VALID_PNG_B64[i : i + 16] for i in range(0, len(VALID_PNG_B64), 16)
    )
    assets = {"img-1": {"type": "image", "format": "png", "data_base64": wrapped}}
    await hf.systemone(
        _request(state="Is <img-1> a receipt for a refund?", assets=assets)
    )

    assert hf.state.pipeline.calls[0]["assets"]["img-1"]["data_base64"] == (
        f"data:image/png;base64,{VALID_PNG_B64}"
    )


@pytest.mark.parametrize(
    "asset",
    [
        {
            "type": "image",
            "format": "png",
            "data_base64": "http://169.254.169.254/latest/meta-data",
        },
        {"type": "image", "format": "png", "data_base64": "/etc/passwd"},
        {"type": "image", "format": "png", "data_base64": "not base64!"},
        {"type": "image", "format": "svg", "data_base64": VALID_PNG_B64},
        {
            "type": "image",
            "format": "png",
            "data_base64": base64.b64encode(_png_bytes(200, 512)).decode(),
        },
    ],
)
@pytest.mark.anyio
async def test_unsafe_assets_are_rejected_with_422(asset):
    with pytest.raises(HTTPException) as excinfo:
        await hf.systemone(_request(assets={"img-1": asset}))

    assert excinfo.value.status_code == 422
    detail = excinfo.value.detail
    assert isinstance(detail, list)
    assert detail[0]["loc"] == ("body", "assets")


@pytest.mark.anyio
async def test_unexpected_asset_keys_are_rejected_with_422():
    with pytest.raises(HTTPException) as excinfo:
        await hf.systemone(
            _request(
                assets={
                    "": {
                        "type": "image",
                        "format": "png",
                        "data_base64": VALID_PNG_B64,
                    }
                }
            )
        )

    assert excinfo.value.status_code == 422
    assert "asset reference keys" in excinfo.value.detail[0]["msg"]


@pytest.mark.anyio
async def test_a_malformed_question_is_a_422_with_a_detail_list():
    with pytest.raises(HTTPException) as excinfo:
        await hf.systemone(_request(questions={"bad": {"type": "bogus"}}))

    assert excinfo.value.status_code == 422
    detail = excinfo.value.detail
    assert isinstance(detail, list) and len(detail) == 1
    assert detail[0]["loc"] == ("body", "questions")
    assert detail[0]["type"] == "value_error"
    assert "Question 'bad'" in detail[0]["msg"]
    assert "noul, choice, score" in detail[0]["msg"]


@pytest.mark.anyio
async def test_a_choice_question_without_criteria_is_a_422():
    with pytest.raises(HTTPException) as excinfo:
        await hf.systemone(
            _request(questions={"tone": {"type": "choice", "criteria": {}}})
        )

    assert excinfo.value.status_code == 422
    assert "needs `criteria`" in excinfo.value.detail[0]["msg"]


@pytest.mark.anyio
async def test_validation_uses_the_decision_config_override(monkeypatch):
    from transformers.decision import DecisionConfig

    config = DecisionConfig(
        labels={"choice": ["A"], "score": ["A", "B"], "noul": ["Yes", "No"]}
    )
    monkeypatch.setattr(hf.state, "decision_config", config)

    with pytest.raises(HTTPException) as excinfo:
        await hf.systemone(_request())

    assert excinfo.value.status_code == 422
    detail = excinfo.value.detail
    assert isinstance(detail, list)
    assert "at most 1 options for a choice question" in detail[0]["msg"]


@pytest.mark.anyio
async def test_validation_uses_the_loaded_pipelines_decision_config(monkeypatch):
    from transformers.decision import DecisionConfig

    monkeypatch.setattr(
        hf.state.pipeline,
        "decision_config",
        DecisionConfig(
            labels={"choice": ["A"], "score": ["A", "B"], "noul": ["Yes", "No"]}
        ),
        raising=False,
    )

    with pytest.raises(HTTPException) as excinfo:
        await hf.systemone(_request())

    assert excinfo.value.status_code == 422
    detail = excinfo.value.detail
    assert isinstance(detail, list)
    assert detail[0]["loc"] == ("body", "questions")
    assert detail[0]["type"] == "value_error"
    assert "at most 1 options for a choice question" in detail[0]["msg"]


@pytest.mark.anyio
async def test_an_unloaded_model_is_reported_before_question_validation():
    hf.state.model = None

    with pytest.raises(RuntimeError, match="Model not loaded"):
        await hf.systemone(_request(questions={"bad": {"type": "bogus"}}))


def test_question_count_is_bounded_to_one_through_sixty_four():
    questions = {f"q{i}": {"type": "noul"} for i in range(64)}
    assert (
        len(
            hf.SystemOneRequest(
                model="decision:demo", state="s", questions=questions
            ).questions
        )
        == 64
    )

    with pytest.raises(ValidationError):
        hf.SystemOneRequest(model="decision:demo", state="s", questions={})
    with pytest.raises(ValidationError):
        hf.SystemOneRequest(
            model="decision:demo",
            state="s",
            questions={**questions, "q64": {"type": "noul"}},
        )


def test_assets_are_bounded_to_four():
    assets = {
        f"img-{i}": {
            "type": "image",
            "format": "png",
            "data_base64": VALID_PNG_B64,
        }
        for i in range(4)
    }
    request = hf.SystemOneRequest(
        model="decision:demo",
        state="s",
        questions={"q": {"type": "noul"}},
        assets=assets,
    )
    assert len(request.assets) == 4

    with pytest.raises(ValidationError):
        hf.SystemOneRequest(
            model="decision:demo",
            state="s",
            questions={"q": {"type": "noul"}},
            assets={**assets, "img-4": assets["img-0"]},
        )


def test_unknown_request_fields_are_rejected_like_the_runtime():
    with pytest.raises(ValidationError):
        hf.SystemOneRequest(
            model="decision:demo",
            state="s",
            questions={"q": {"type": "noul"}},
            stream=True,
        )


@pytest.mark.anyio
async def test_a_pipeline_value_error_is_a_400():
    message = "Images need a model whose processor handles them."
    hf.state.pipeline = _FakeDecisionPipeline(error=ValueError(message))

    with pytest.raises(HTTPException) as excinfo:
        await hf.systemone(_request())

    assert excinfo.value.status_code == 400
    assert excinfo.value.detail == message


@pytest.mark.anyio
async def test_an_unexpected_pipeline_error_is_a_500():
    hf.state.pipeline = _FakeDecisionPipeline(error=RuntimeError("boom"))

    with pytest.raises(HTTPException) as excinfo:
        await hf.systemone(_request())

    assert excinfo.value.status_code == 500
    assert excinfo.value.detail == "boom"


@pytest.mark.anyio
async def test_pipeline_errors_do_not_echo_base64_payloads(caplog):
    secret = "A" * 5000
    hf.state.pipeline = _FakeDecisionPipeline(
        error=ValueError(f"bad image data:image/png;base64,{secret}")
    )

    with (
        caplog.at_level(logging.INFO, logger="solar_host.servers.hf_server"),
        pytest.raises(HTTPException) as excinfo,
    ):
        await hf.systemone(_request())

    assert excinfo.value.status_code == 400
    assert "A" * 64 not in excinfo.value.detail
    assert "[redacted]" in excinfo.value.detail
    log_text = "\n".join(record.getMessage() for record in caplog.records)
    assert "A" * 64 not in log_text


def test_sanitize_decision_error_keeps_long_paths_and_model_ids():
    model_id = "org/verylongmodelnamewithoutseparators000000000000000000000000000"
    path = "/srv/models/verylongcheckpointdirectorynamewithoutdashes/checkpoint/0001"

    message = sanitize_decision_error(
        ValueError(f"Could not load {model_id} from {path}")
    )

    assert model_id in message
    assert path in message


@pytest.mark.anyio
async def test_decision_inference_runs_off_the_event_loop_thread():
    pipeline = _FakeDecisionPipeline()
    worker_threads: list[int] = []

    class _RecordingPipeline(_FakeDecisionPipeline):
        def preprocess(self, request):
            worker_threads.append(threading.get_ident())
            return super().preprocess(request)

    pipeline = _RecordingPipeline()
    hf.state.pipeline = pipeline
    main_thread = threading.get_ident()

    await hf.systemone(_request())

    assert worker_threads and worker_threads[0] != main_thread


@pytest.mark.anyio
async def test_asset_sanitization_runs_off_the_event_loop_thread(monkeypatch):
    worker_threads: list[int] = []
    real_sanitize = hf.sanitize_systemone_assets

    def _recording_sanitize(assets):
        worker_threads.append(threading.get_ident())
        return real_sanitize(assets)

    monkeypatch.setattr(hf, "sanitize_systemone_assets", _recording_sanitize)
    assets = {
        "img-1": {
            "type": "image",
            "format": "png",
            "data_base64": VALID_PNG_B64,
        }
    }
    main_thread = threading.get_ident()
    pipeline = _FakeDecisionPipeline()
    hf.state.pipeline = pipeline

    await hf.systemone(
        _request(state="Is <img-1> a receipt for a refund?", assets=assets)
    )

    assert worker_threads and worker_threads[0] != main_thread
    assert pipeline.calls[0]["assets"]["img-1"]["data_base64"] == (
        f"data:image/png;base64,{VALID_PNG_B64}"
    )


@pytest.mark.anyio
async def test_a_non_decision_model_is_refused():
    hf.state.model_type = "causal"

    with pytest.raises(HTTPException) as excinfo:
        await hf.systemone(_request())

    assert excinfo.value.status_code == 501
    assert "decision models" in excinfo.value.detail


@pytest.mark.anyio
async def test_the_request_and_complete_lines_match_the_runner_parser(caplog):
    runner = HuggingFaceRunner()
    with caplog.at_level(logging.INFO, logger="solar_host.servers.hf_server"):
        await hf.systemone(_request())

    messages = [record.getMessage() for record in caplog.records]
    request_line = next(m for m in messages if m.startswith("[REQUEST]"))
    complete_line = next(m for m in messages if m.startswith("[COMPLETE]"))
    start = runner._re_request_start.search(request_line)
    assert start is not None
    assert start.groups() == ("decision:demo", "/v1/systemone")
    complete = runner._re_request_complete.search(complete_line)
    assert complete is not None
    assert complete.group(1) == "decision:demo"
    # The runner turns group(2) into generated_tokens/decode_tps, and a
    # decision request generates nothing: the prompt count belongs to the
    # response usage only.
    assert complete.group(2) == "0"
    assert complete.group(3) is not None

    context = runner.initialize_context()
    busy = runner.parse_log_line("inst-1", request_line, context)
    idle = runner.parse_log_line("inst-1", complete_line, context)

    assert busy is not None and busy.busy is True
    assert idle is not None and idle.busy is False
    assert idle.generated_tokens == 0
    assert idle.decode_tps in (0.0, None)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("error", "status"),
    [(ValueError("images need a processor"), 400), (RuntimeError("boom"), 500)],
)
async def test_failed_requests_log_error_and_no_complete(caplog, error, status):
    runner = HuggingFaceRunner()
    hf.state.pipeline = _FakeDecisionPipeline(error=error)
    with (
        caplog.at_level(logging.INFO, logger="solar_host.servers.hf_server"),
        pytest.raises(HTTPException) as excinfo,
    ):
        await hf.systemone(_request())

    assert excinfo.value.status_code == status
    messages = [record.getMessage() for record in caplog.records]
    assert any(runner._re_request_start.search(m) for m in messages)
    error_lines = [m for m in messages if m.startswith("[ERROR]")]
    assert error_lines == [f"[ERROR] {error!s}"]
    assert any(runner._re_error.search(m) for m in messages)
    assert not any(m.startswith("[COMPLETE]") for m in messages)


def test_the_decision_model_type_reports_its_base_capability():
    assert hf.MODEL_TYPE_CAPABILITIES["decision"] == ["decision"]
    assert hf._capabilities_for("decision", None) == ["decision"]
    assert hf._capabilities_for("decision", SimpleNamespace()) == ["decision"]


@pytest.mark.anyio
async def test_models_list_marks_text_only_decision_models_without_multimodal():
    payload = await hf.list_models(True)

    assert payload["models"][0]["release_date"] == ""
    assert payload["models"][0]["capabilities"] == ["decision"]
    assert payload["data"][0]["capabilities"] == ["decision"]


@pytest.mark.anyio
async def test_models_list_adds_multimodal_when_the_processor_has_an_image_processor(
    monkeypatch,
):
    processor = SimpleNamespace(image_processor=object())
    monkeypatch.setattr(hf.state, "processor", processor)

    payload = await hf.list_models(True)

    assert hf._capabilities_for("decision", processor) == ["decision", "multimodal"]
    assert payload["models"][0]["capabilities"] == ["decision", "multimodal"]
    assert payload["data"][0]["capabilities"] == ["decision", "multimodal"]


class _FakeTokenizer:
    pad_token = "<pad>"
    eos_token = "</s>"


class _FakeModel:
    def __init__(self):
        self.moved_to = None
        self.eval_called = False

    def to(self, device=None):
        self.moved_to = device
        return self

    def eval(self):
        self.eval_called = True
        return self


class _FakeProcessor(ProcessorMixin):
    attributes: ClassVar[list[str]] = []

    def __init__(self, tokenizer, image_processor=None):
        self.tokenizer = tokenizer
        if image_processor is not None:
            self.image_processor = image_processor


def _load_decision_state(
    monkeypatch,
    *,
    processor: _FakeProcessor | None = None,
    processor_error: Exception | None = None,
    processor_result=None,
    tokenizer: _FakeTokenizer | None = None,
    tokenizer_error: Exception | None = None,
    decision_config: str | None = None,
    resolved_decision_config=None,
):
    import transformers

    tokenizer = tokenizer or _FakeTokenizer()
    if processor_error is not None:

        def _raise_processor(*args, **kwargs):
            raise processor_error

        monkeypatch.setattr(
            transformers.AutoProcessor, "from_pretrained", _raise_processor
        )
    else:
        processor = (
            processor_result
            if processor_result is not None
            else (processor or _FakeProcessor(tokenizer))
        )
        monkeypatch.setattr(
            transformers.AutoProcessor,
            "from_pretrained",
            lambda *args, **kwargs: processor,
        )
    if tokenizer_error is not None:

        def _raise_tokenizer(*args, **kwargs):
            raise tokenizer_error

        monkeypatch.setattr(
            transformers.AutoTokenizer, "from_pretrained", _raise_tokenizer
        )
    else:
        monkeypatch.setattr(
            transformers.AutoTokenizer,
            "from_pretrained",
            lambda *args, **kwargs: tokenizer,
        )

    model = _FakeModel()
    state = hf.ServerState()
    pipeline_kwargs: dict = {}

    class _FakeDecisionPipeline:
        def __init__(self, **kwargs):
            pipeline_kwargs.update(kwargs)
            self.decision_config = (
                resolved_decision_config
                if kwargs.get("decision_config") is None
                and resolved_decision_config is not None
                else kwargs.get("decision_config")
            )
            state.pipeline_instance = self

    monkeypatch.setattr(
        transformers.pipelines, "DecisionPipeline", _FakeDecisionPipeline
    )
    load_calls: list[dict] = []

    def _fake_load(model_id, model_kwargs, *, trust_remote_code):
        load_calls.append(
            {
                "model_id": model_id,
                "model_kwargs": model_kwargs,
                "trust_remote_code": trust_remote_code,
            }
        )
        return model

    monkeypatch.setattr(hf, "_load_decision_model", _fake_load)

    state.load_model(
        model_id="/models/decision",
        model_type="decision",
        alias="decision:demo",
        device="cpu",
        dtype="float32",
        max_length=4096,
        labels=None,
        trust_remote_code=True,
        use_flash_attention=False,
        decision_config=decision_config,
    )
    return state, tokenizer, processor, model, pipeline_kwargs, load_calls


def test_the_decision_load_branch_wires_processor_config_and_pipeline(
    monkeypatch, tmp_path
):
    config_path = tmp_path / "decision.json"
    config_path.write_text(
        '{"temperature": {"choice": 0.5}, "chat_template": "{{ state }}"}',
        encoding="utf-8",
    )
    tokenizer = _FakeTokenizer()
    processor = _FakeProcessor(tokenizer, image_processor=object())

    state, _, _, model, pipeline_kwargs, load_calls = _load_decision_state(
        monkeypatch, processor=processor, decision_config=str(config_path)
    )

    assert state.model is model
    assert state.tokenizer is tokenizer
    assert state.processor is processor
    assert state.model_type == "decision"
    assert state.model.eval_called is True
    assert state.model.moved_to == torch.device("cpu")
    assert state.decision_config.temperature == {"choice": 0.5}
    assert state.decision_config.chat_template == "{{ state }}"
    assert pipeline_kwargs["model"] is model
    assert pipeline_kwargs["tokenizer"] is tokenizer
    assert pipeline_kwargs["processor"] is processor
    assert pipeline_kwargs["decision_config"] is state.decision_config
    assert pipeline_kwargs["device"] == "cpu"
    assert state.pipeline_instance is state.pipeline
    assert load_calls == [
        {
            "model_id": "/models/decision",
            "model_kwargs": {
                "dtype": torch.float32,
                "trust_remote_code": True,
            },
            "trust_remote_code": True,
        }
    ]


def test_the_decision_load_branch_falls_back_to_the_tokenizer(monkeypatch):
    state, tokenizer, _, _, pipeline_kwargs, _ = _load_decision_state(
        monkeypatch, processor_error=OSError("no processor")
    )

    assert state.processor is tokenizer
    assert state.tokenizer is tokenizer
    assert state.decision_config is None
    assert pipeline_kwargs["tokenizer"] is tokenizer
    assert pipeline_kwargs["processor"] is None
    assert pipeline_kwargs["decision_config"] is None


def test_the_decision_load_branch_loads_through_autoprocessor_when_no_tokenizer_ships(
    monkeypatch,
):
    tokenizer = _FakeTokenizer()
    processor = _FakeProcessor(tokenizer, image_processor=object())
    state, _, _, _, pipeline_kwargs, _ = _load_decision_state(
        monkeypatch,
        processor=processor,
        tokenizer_error=OSError("no standalone tokenizer"),
    )

    assert state.processor is processor
    assert state.tokenizer is tokenizer
    assert pipeline_kwargs["tokenizer"] is tokenizer
    assert pipeline_kwargs["processor"] is processor


def test_the_decision_load_branch_pad_token_fallback_applies_to_the_tokenizer(
    monkeypatch,
):
    class _PadlessTokenizer(_FakeTokenizer):
        pad_token = None

    tokenizer = _PadlessTokenizer()
    state, _, _, _, pipeline_kwargs, _ = _load_decision_state(
        monkeypatch,
        processor_error=OSError("no processor"),
        tokenizer=tokenizer,
    )

    assert tokenizer.pad_token == "</s>"
    assert state.processor is tokenizer
    assert state.tokenizer is tokenizer
    assert pipeline_kwargs["tokenizer"] is tokenizer


def test_the_decision_load_branch_adopts_the_pipelines_resolved_config(monkeypatch):
    resolved = SimpleNamespace(labels={"choice": ["A"]})
    state, _, _, _, pipeline_kwargs, _ = _load_decision_state(
        monkeypatch, resolved_decision_config=resolved
    )

    assert pipeline_kwargs["decision_config"] is None
    assert state.decision_config is resolved


def test_the_decision_load_branch_handles_autoprocessor_returning_a_tokenizer(
    monkeypatch,
):
    returned = _FakeTokenizer()
    state, _, _, _, pipeline_kwargs, _ = _load_decision_state(
        monkeypatch, processor_result=returned
    )

    assert state.processor is returned
    assert state.tokenizer is returned
    assert pipeline_kwargs["tokenizer"] is returned
    assert pipeline_kwargs["processor"] is None


def test_load_model_clears_stale_pipeline_and_processor(monkeypatch):
    import transformers

    state = hf.ServerState()
    state.pipeline = object()
    state.processor = object()

    def _fail_tokenizer(*args, **kwargs):
        raise OSError("missing tokenizer")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", _fail_tokenizer)

    with pytest.raises(OSError):
        state.load_model(
            model_id="/models/plain",
            model_type="causal",
            alias="llm",
            device="cpu",
            dtype="float32",
            max_length=4096,
            labels=None,
            trust_remote_code=False,
            use_flash_attention=False,
        )

    assert state.pipeline is None
    assert state.processor is None


def test_the_decision_load_branch_records_multimodal_for_an_image_processor(
    monkeypatch,
):
    tokenizer = _FakeTokenizer()
    processor = _FakeProcessor(tokenizer, image_processor=object())
    state, _, _, _, _, _ = _load_decision_state(monkeypatch, processor=processor)

    assert hf._capabilities_for(state.model_type, state.processor) == [
        "decision",
        "multimodal",
    ]


def test_the_http_route_returns_answers_usage_and_ignores_danger_zone_headers():
    from fastapi.testclient import TestClient

    with TestClient(hf.app) as client:
        response = client.post(
            "/v1/systemone",
            headers={
                "TypeSafe-Danger-Zone-Images": "true",
                "TypeSafe-Danger-Zone-Long-Context": "true",
            },
            json={
                "model": "decision:demo",
                "state": "I was charged twice and want a refund.",
                "questions": QUESTIONS,
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "model": "decision:demo",
        "answers": ANSWERS,
        "usage": {"input_tokens": 17, "output_tokens": 0},
    }


def test_the_http_route_rejects_a_schema_invalid_request_with_422_detail():
    from fastapi.testclient import TestClient

    with TestClient(hf.app) as client:
        response = client.post(
            "/v1/systemone",
            json={"model": "decision:demo", "state": "s", "questions": {}},
        )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert isinstance(detail, list) and detail
    assert detail[0]["loc"][0] == "body"


def test_the_http_route_validation_does_not_echo_asset_payloads():
    from fastapi.testclient import TestClient

    assets = {
        f"img-{index}": {
            "type": "image",
            "format": "png",
            "data_base64": VALID_PNG_B64,
        }
        for index in range(5)
    }
    with TestClient(hf.app) as client:
        response = client.post(
            "/v1/systemone",
            json={
                "model": "decision:demo",
                "state": "s",
                "questions": {"q": {"type": "noul"}},
                "assets": assets,
            },
        )

    assert response.status_code == 422
    assert VALID_PNG_B64 not in response.text


def test_the_http_route_returns_the_parse_questions_detail_list():
    from fastapi.testclient import TestClient

    with TestClient(hf.app) as client:
        response = client.post(
            "/v1/systemone",
            json={
                "model": "decision:demo",
                "state": "s",
                "questions": {"bad": {"type": "bogus"}},
            },
        )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert len(detail) == 1
    assert detail[0]["loc"] == ["body", "questions"]
    assert detail[0]["type"] == "value_error"
    assert "Question 'bad'" in detail[0]["msg"]


def test_parse_args_accepts_the_decision_model_type_and_override():
    args = hf.parse_args(
        [
            "--model-id",
            "/models/decision",
            "--model-type",
            "decision",
            "--alias",
            "decision:demo",
            "--port",
            "3602",
            "--decision-config",
            "/models/decision/decision.json",
        ]
    )

    assert args.model_type == "decision"
    assert args.decision_config == "/models/decision/decision.json"


def test_parse_args_decision_config_defaults_to_none():
    args = hf.parse_args(
        [
            "--model-id",
            "/models/decision",
            "--model-type",
            "decision",
            "--alias",
            "decision:demo",
            "--port",
            "3602",
        ]
    )

    assert args.decision_config is None


def test_main_forwards_the_decision_config_file_to_load_model(monkeypatch, tmp_path):
    config_path = tmp_path / "decision.json"
    loaded: dict = {}

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hf_server",
            "--model-id",
            "/models/decision",
            "--model-type",
            "decision",
            "--alias",
            "decision:demo",
            "--port",
            "3602",
            "--decision-config",
            str(config_path),
        ],
    )
    monkeypatch.setattr(hf.state, "load_model", lambda **kwargs: loaded.update(kwargs))
    monkeypatch.setattr(
        hf.uvicorn, "run", lambda *args, **kwargs: loaded.update({"ran": True})
    )

    hf.main()

    assert loaded["decision_config"] == str(config_path)
    assert loaded["model_type"] == "decision"
    assert loaded["ran"] is True


def _no_decision_head(monkeypatch):
    import transformers

    def _raise(model_id, **kwargs):
        raise ValueError(f"{model_id} has no JevForDecision head next to its weights.")

    monkeypatch.setattr(
        transformers.AutoModelForDecision,
        "from_pretrained",
        staticmethod(_raise),
    )


def test_load_decision_model_uses_auto_model_for_decision_first(monkeypatch):
    import transformers

    sentinel = object()
    calls: list[tuple] = []

    monkeypatch.setattr(
        transformers.AutoModelForDecision,
        "from_pretrained",
        staticmethod(
            lambda model_id, **kwargs: calls.append((model_id, kwargs)) or sentinel
        ),
    )
    monkeypatch.setattr(
        "transformers.cli.serving.utils.decision_model_class",
        lambda model_id: pytest.fail(
            "must not probe the CLI helper when AutoModelForDecision loads"
        ),
    )

    result = hf._load_decision_model(
        "/models/decision", {"dtype": "float32"}, trust_remote_code=True
    )

    assert result is sentinel
    assert calls == [("/models/decision", {"dtype": "float32"})]


def test_load_decision_model_uses_the_detected_decision_class(monkeypatch):
    sentinel = object()
    calls: list[tuple] = []

    class FakeDecisionClass:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls.append((model_id, kwargs))
            return sentinel

    _no_decision_head(monkeypatch)
    monkeypatch.setattr(
        "transformers.cli.serving.utils.decision_model_class",
        lambda model_id: FakeDecisionClass,
    )

    result = hf._load_decision_model(
        "/models/decision", {"dtype": "float32"}, trust_remote_code=True
    )

    assert result is sentinel
    assert calls == [("/models/decision", {"dtype": "float32"})]


def test_load_decision_model_falls_back_to_the_checkpoint_architecture(monkeypatch):
    import transformers

    sentinel = object()
    model_calls: list[tuple] = []
    config_calls: list[tuple] = []

    class FakeArchitecture:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            model_calls.append((model_id, kwargs))
            return sentinel

    def _auto_config(model_id, **kwargs):
        config_calls.append((model_id, kwargs))
        return SimpleNamespace(architectures=["FakeArchitecture"])

    _no_decision_head(monkeypatch)
    monkeypatch.setattr(
        "transformers.cli.serving.utils.decision_model_class",
        lambda model_id: None,
    )
    monkeypatch.setattr(
        transformers.AutoConfig, "from_pretrained", staticmethod(_auto_config)
    )
    monkeypatch.setattr(
        transformers, "FakeArchitecture", FakeArchitecture, raising=False
    )

    result = hf._load_decision_model(
        "/models/plain", {"dtype": "float32"}, trust_remote_code=True
    )

    assert result is sentinel
    assert config_calls == [("/models/plain", {"trust_remote_code": True})]
    assert model_calls == [("/models/plain", {"dtype": "float32"})]


def test_load_decision_model_uses_multimodal_lm_for_a_multimodal_config(monkeypatch):
    import transformers

    sentinel = object()
    calls: list[tuple] = []
    _no_decision_head(monkeypatch)
    monkeypatch.setattr(
        "transformers.cli.serving.utils.decision_model_class",
        lambda model_id: None,
    )
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        staticmethod(
            lambda *args, **kwargs: SimpleNamespace(
                model_type="llava", architectures=[]
            )
        ),
    )
    monkeypatch.setattr(
        transformers.AutoModelForMultimodalLM,
        "from_pretrained",
        staticmethod(
            lambda model_id, **kwargs: calls.append((model_id, kwargs)) or sentinel
        ),
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(
            lambda *args, **kwargs: pytest.fail("must not fall back to the causal LM")
        ),
    )

    result = hf._load_decision_model(
        "/models/multimodal", {"dtype": "float32"}, trust_remote_code=True
    )

    assert result is sentinel
    assert calls == [("/models/multimodal", {"dtype": "float32"})]


def test_load_decision_model_falls_back_to_causal_lm_without_an_architecture(
    monkeypatch,
):
    import transformers

    sentinel = object()
    calls: list[tuple] = []
    _no_decision_head(monkeypatch)
    monkeypatch.setattr(
        "transformers.cli.serving.utils.decision_model_class",
        lambda model_id: None,
    )
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        staticmethod(lambda *args, **kwargs: SimpleNamespace(architectures=[])),
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(
            lambda model_id, **kwargs: calls.append((model_id, kwargs)) or sentinel
        ),
    )

    result = hf._load_decision_model(
        "/models/plain", {"dtype": "float32"}, trust_remote_code=False
    )

    assert result is sentinel
    assert calls == [("/models/plain", {"dtype": "float32"})]


def test_load_decision_model_falls_back_to_causal_lm_for_unknown_architecture(
    monkeypatch,
):
    import transformers

    sentinel = object()
    calls: list[tuple] = []
    _no_decision_head(monkeypatch)
    monkeypatch.setattr(
        "transformers.cli.serving.utils.decision_model_class",
        lambda model_id: None,
    )
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        staticmethod(
            lambda *args, **kwargs: SimpleNamespace(architectures=["NotARealClass"])
        ),
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(
            lambda model_id, **kwargs: calls.append((model_id, kwargs)) or sentinel
        ),
    )

    result = hf._load_decision_model(
        "/models/plain", {"dtype": "float32"}, trust_remote_code=False
    )

    assert result is sentinel
    assert calls == [("/models/plain", {"dtype": "float32"})]


def test_load_decision_model_survives_a_missing_serving_helper(monkeypatch):
    import transformers

    sentinel = object()
    calls: list[tuple] = []

    def _raise_import(model_id):
        raise ImportError("serving helper unavailable")

    _no_decision_head(monkeypatch)
    monkeypatch.setattr(
        "transformers.cli.serving.utils.decision_model_class", _raise_import
    )
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        staticmethod(lambda *args, **kwargs: SimpleNamespace(architectures=[])),
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(
            lambda model_id, **kwargs: calls.append((model_id, kwargs)) or sentinel
        ),
    )

    result = hf._load_decision_model(
        "/models/plain", {"dtype": "float32"}, trust_remote_code=False
    )

    assert result is sentinel
    assert calls == [("/models/plain", {"dtype": "float32"})]


def test_load_decision_model_propagates_checkpoint_read_errors(monkeypatch):
    import transformers

    def _raise_oserror(model_id):
        raise OSError("unreadable checkpoint config")

    _no_decision_head(monkeypatch)
    monkeypatch.setattr(
        "transformers.cli.serving.utils.decision_model_class", _raise_oserror
    )
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        staticmethod(lambda *args, **kwargs: pytest.fail("must not fall back")),
    )

    with pytest.raises(OSError, match="unreadable checkpoint config"):
        hf._load_decision_model(
            "/models/broken", {"dtype": "float32"}, trust_remote_code=False
        )


def test_load_decision_model_propagates_auto_model_decision_read_errors(monkeypatch):
    import transformers

    def _raise_oserror(model_id, **kwargs):
        raise OSError("unreadable checkpoint config")

    monkeypatch.setattr(
        transformers.AutoModelForDecision,
        "from_pretrained",
        staticmethod(_raise_oserror),
    )
    monkeypatch.setattr(
        "transformers.cli.serving.utils.decision_model_class",
        lambda model_id: pytest.fail("must not fall back after a read error"),
    )

    with pytest.raises(OSError, match="unreadable checkpoint config"):
        hf._load_decision_model(
            "/models/broken", {"dtype": "float32"}, trust_remote_code=False
        )
