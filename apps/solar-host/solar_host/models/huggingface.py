"""HuggingFace backend configuration models."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _strip_api_key(data: Any) -> Any:
    """Remove api_key from old configs - instances use host API key."""
    if isinstance(data, dict):
        data.pop("api_key", None)
    return data


_FILE_FILTERS_DESCRIPTION = (
    "HuggingFace download filters (allow_patterns) applied when pulling the "
    "model, e.g. ['*.safetensors', 'tokenizer*']"
)


class HuggingFaceCausalConfig(BaseModel):
    """Configuration for a HuggingFace AutoModelForCausalLM instance.

    Note: api_key is NOT a config parameter - instances always use the host's API key.
    """

    model_config = ConfigDict(protected_namespaces=())

    @model_validator(mode="before")
    @classmethod
    def strip_api_key(cls, data: Any) -> Any:
        return _strip_api_key(data)

    backend_type: Literal["huggingface_causal"] = Field(
        default="huggingface_causal", description="Backend type identifier"
    )
    model_source: str | None = Field(
        default=None, description="Model source URI (e.g. local://model_dir)"
    )
    model_id: str | None = Field(
        default=None,
        description="HuggingFace model ID or local path (e.g., 'meta-llama/Llama-2-7b-hf')",
    )
    file_filters: list[str] | None = Field(
        default=None,
        description=_FILE_FILTERS_DESCRIPTION,
    )

    @model_validator(mode="after")
    def check_model_id_or_source(self) -> "HuggingFaceCausalConfig":
        if not self.model_id and not self.model_source:
            raise ValueError("Either 'model_id' or 'model_source' must be provided")
        return self

    alias: str = Field(..., description="Model alias (e.g., llama2:7b)")
    device: str = Field(
        default="auto", description="Device to run on: auto, cuda, mps (Mac), cpu"
    )
    dtype: str = Field(
        default="auto", description="Data type: auto, float16, bfloat16, float32"
    )
    max_length: int = Field(default=4096, description="Maximum sequence length")
    trust_remote_code: bool = Field(
        default=False, description="Whether to trust remote code from HuggingFace"
    )
    use_flash_attention: bool = Field(
        default=True, description="Use Flash Attention 2 if available"
    )
    host: str = Field(default="0.0.0.0", description="Host to bind to")
    port: int | None = Field(
        default=None, description="Port (auto-assigned if not specified)"
    )


class HuggingFaceClassificationConfig(BaseModel):
    """Configuration for a HuggingFace AutoModelForSequenceClassification instance.

    Note: api_key is NOT a config parameter - instances always use the host's API key.
    """

    model_config = ConfigDict(protected_namespaces=())

    @model_validator(mode="before")
    @classmethod
    def strip_api_key(cls, data: Any) -> Any:
        return _strip_api_key(data)

    backend_type: Literal["huggingface_classification"] = Field(
        default="huggingface_classification", description="Backend type identifier"
    )
    model_source: str | None = Field(
        default=None, description="Model source URI (e.g. local://model_dir)"
    )
    model_id: str | None = Field(
        default=None, description="HuggingFace model ID or local path"
    )
    file_filters: list[str] | None = Field(
        default=None,
        description=_FILE_FILTERS_DESCRIPTION,
    )

    @model_validator(mode="after")
    def check_model_id_or_source(self) -> "HuggingFaceClassificationConfig":
        if not self.model_id and not self.model_source:
            raise ValueError("Either 'model_id' or 'model_source' must be provided")
        return self

    alias: str = Field(..., description="Model alias (e.g., classifier:deberta)")
    device: str = Field(
        default="auto", description="Device to run on: auto, cuda, mps (Mac), cpu"
    )
    dtype: str = Field(
        default="auto", description="Data type: auto, float16, bfloat16, float32"
    )
    max_length: int = Field(
        default=512, description="Maximum sequence length for classification"
    )
    labels: list[str] | None = Field(
        default=None, description="Optional label names mapping (index -> label name)"
    )
    trust_remote_code: bool = Field(
        default=False, description="Whether to trust remote code from HuggingFace"
    )
    host: str = Field(default="0.0.0.0", description="Host to bind to")
    port: int | None = Field(
        default=None, description="Port (auto-assigned if not specified)"
    )


class HuggingFaceEmbeddingConfig(BaseModel):
    """Configuration for a HuggingFace embedding model instance using AutoModel.

    Note: api_key is NOT a config parameter - instances always use the host's API key.
    """

    model_config = ConfigDict(protected_namespaces=())

    @model_validator(mode="before")
    @classmethod
    def strip_api_key(cls, data: Any) -> Any:
        return _strip_api_key(data)

    backend_type: Literal["huggingface_embedding"] = Field(
        default="huggingface_embedding", description="Backend type identifier"
    )
    model_source: str | None = Field(
        default=None, description="Model source URI (e.g. local://model_dir)"
    )
    model_id: str | None = Field(
        default=None,
        description="HuggingFace model ID or local path (e.g., 'sentence-transformers/all-MiniLM-L6-v2')",
    )
    file_filters: list[str] | None = Field(
        default=None,
        description=_FILE_FILTERS_DESCRIPTION,
    )

    @model_validator(mode="after")
    def check_model_id_or_source(self) -> "HuggingFaceEmbeddingConfig":
        if not self.model_id and not self.model_source:
            raise ValueError("Either 'model_id' or 'model_source' must be provided")
        return self

    alias: str = Field(..., description="Model alias (e.g., embed:minilm)")
    device: str = Field(
        default="auto", description="Device to run on: auto, cuda, mps (Mac), cpu"
    )
    dtype: str = Field(
        default="auto", description="Data type: auto, float16, bfloat16, float32"
    )
    max_length: int = Field(
        default=512, description="Maximum sequence length for embeddings"
    )
    normalize_embeddings: bool = Field(
        default=True, description="L2 normalize output embedding vectors"
    )
    trust_remote_code: bool = Field(
        default=False, description="Whether to trust remote code from HuggingFace"
    )
    host: str = Field(default="0.0.0.0", description="Host to bind to")
    port: int | None = Field(
        default=None, description="Port (auto-assigned if not specified)"
    )


class HuggingFaceVisionConfig(BaseModel):
    """Configuration for a HuggingFace vision/multimodal (image-text-to-text) instance.

    Loaded via AutoModelForImageTextToText (or AutoModelForVision2Seq fallback)
    plus AutoProcessor for image preprocessing.

    Note: api_key is NOT a config parameter - instances always use the host's API key.
    """

    model_config = ConfigDict(protected_namespaces=())

    @model_validator(mode="before")
    @classmethod
    def strip_api_key(cls, data: Any) -> Any:
        return _strip_api_key(data)

    backend_type: Literal["huggingface_vision"] = Field(
        default="huggingface_vision", description="Backend type identifier"
    )
    model_source: str | None = Field(
        default=None, description="Model source URI (e.g. local://model_dir)"
    )
    model_id: str | None = Field(
        default=None,
        description="HuggingFace model ID or local path (e.g., 'Qwen/Qwen2.5-VL-7B-Instruct')",
    )
    file_filters: list[str] | None = Field(
        default=None,
        description=_FILE_FILTERS_DESCRIPTION,
    )

    @model_validator(mode="after")
    def check_model_id_or_source(self) -> "HuggingFaceVisionConfig":
        if not self.model_id and not self.model_source:
            raise ValueError("Either 'model_id' or 'model_source' must be provided")
        return self

    alias: str = Field(..., description="Model alias (e.g., qwen-vl:7b)")
    device: str = Field(
        default="auto", description="Device to run on: auto, cuda, mps (Mac), cpu"
    )
    dtype: str = Field(
        default="auto", description="Data type: auto, float16, bfloat16, float32"
    )
    max_length: int = Field(default=4096, description="Maximum sequence length")
    trust_remote_code: bool = Field(
        default=False, description="Whether to trust remote code from HuggingFace"
    )
    use_flash_attention: bool = Field(
        default=True, description="Use Flash Attention 2 if available"
    )
    host: str = Field(default="0.0.0.0", description="Host to bind to")
    port: int | None = Field(
        default=None, description="Port (auto-assigned if not specified)"
    )


class HuggingFaceAudioConfig(BaseModel):
    """Configuration for a HuggingFace speech-to-text instance.

    Serves ``pipeline("automatic-speech-recognition")`` with
    ``WhisperForConditionalGeneration`` / ``AutoModelForSpeechSeq2Seq``.
    ``chunk_length_s`` enables chunked long-form transcription; the upload is
    decoded to 16 kHz mono float32 by ffmpeg on the host.

    Note: api_key is NOT a config parameter - instances always use the host's API key.
    """

    model_config = ConfigDict(protected_namespaces=())

    @model_validator(mode="before")
    @classmethod
    def strip_api_key(cls, data: Any) -> Any:
        return _strip_api_key(data)

    backend_type: Literal["huggingface_audio"] = Field(
        default="huggingface_audio", description="Backend type identifier"
    )
    model_source: str | None = Field(
        default=None, description="Model source URI (e.g. local://model_dir)"
    )
    model_id: str | None = Field(
        default=None,
        description=(
            "HuggingFace model ID or local path " "(e.g., 'openai/whisper-large-v3')"
        ),
    )
    file_filters: list[str] | None = Field(
        default=None,
        description=_FILE_FILTERS_DESCRIPTION,
    )

    @model_validator(mode="after")
    def check_model_id_or_source(self) -> "HuggingFaceAudioConfig":
        if not self.model_id and not self.model_source:
            raise ValueError("Either 'model_id' or 'model_source' must be provided")
        return self

    alias: str = Field(..., description="Model alias (e.g., whisper-hu)")
    device: str = Field(
        default="auto", description="Device to run on: auto, cuda, mps (Mac), cpu"
    )
    dtype: str = Field(
        default="auto", description="Data type: auto, float16, bfloat16, float32"
    )
    language: str | None = Field(
        default=None, description="Language code; omit for model auto-detection"
    )
    chunk_length_s: float = Field(
        default=30.0, gt=0, description="Chunk length for long-form transcription"
    )
    batch_size: int = Field(default=8, ge=1, description="Inference batch size")
    trust_remote_code: bool = Field(
        default=False, description="Whether to trust remote code from HuggingFace"
    )
    host: str = Field(default="0.0.0.0", description="Host to bind to")
    port: int | None = Field(
        default=None, description="Port (auto-assigned if not specified)"
    )


class HuggingFaceDecisionConfig(BaseModel):
    """Configuration for a HuggingFace decision-model instance.

    Serves Transformers' decision pipeline behind ``POST /v1/systemone``. The
    model repo carries its own ``decision.json`` and ``decision_template.jinja``;
    ``decision_config`` overrides the path to the config file.

    Note: api_key is NOT a config parameter - instances always use the host's API key.
    """

    model_config = ConfigDict(protected_namespaces=())

    @model_validator(mode="before")
    @classmethod
    def strip_api_key(cls, data: Any) -> Any:
        return _strip_api_key(data)

    backend_type: Literal["huggingface_decision"] = Field(
        default="huggingface_decision", description="Backend type identifier"
    )
    model_source: str | None = Field(
        default=None, description="Model source URI (e.g. local://model_dir)"
    )
    model_id: str | None = Field(
        default=None,
        description="HuggingFace model ID or local path of a decision model",
    )
    file_filters: list[str] | None = Field(
        default=None,
        description=_FILE_FILTERS_DESCRIPTION,
    )

    @model_validator(mode="after")
    def check_model_id_or_source(self) -> "HuggingFaceDecisionConfig":
        if not self.model_id and not self.model_source:
            raise ValueError("Either 'model_id' or 'model_source' must be provided")
        return self

    alias: str = Field(..., description="Model alias (e.g., decision:typesafe)")
    device: str = Field(
        default="auto", description="Device to run on: auto, cuda, mps (Mac), cpu"
    )
    dtype: str = Field(
        default="auto", description="Data type: auto, float16, bfloat16, float32"
    )
    trust_remote_code: bool = Field(
        default=False, description="Whether to trust remote code from HuggingFace"
    )
    decision_config: str | None = Field(
        default=None,
        description=(
            "Optional path to a decision.json override; when unset the pipeline "
            "reads the model repo's own decision.json / decision_template.jinja"
        ),
    )
    host: str = Field(default="0.0.0.0", description="Host to bind to")
    port: int | None = Field(
        default=None, description="Port (auto-assigned if not specified)"
    )
