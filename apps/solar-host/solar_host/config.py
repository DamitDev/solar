"""Configuration management for solar-host."""

import json
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from solar_host.models.base import Instance, InstanceStatus
from solar_host.models.huggingface import (
    HuggingFaceAudioConfig,
    HuggingFaceCausalConfig,
    HuggingFaceClassificationConfig,
    HuggingFaceDecisionConfig,
    HuggingFaceEmbeddingConfig,
    HuggingFaceVisionConfig,
)
from solar_host.models.llamacpp import LlamaCppConfig
from solar_host.models.nemospeech import NemoSpeechConfig
from solar_host.models.sglang import SglangConfig
from solar_host.models.vllm import VllmConfig
from solar_host.models.whispercpp import WhisperCppConfig

logger = logging.getLogger(__name__)

# Under pytest, never read the developer-local .env — the test suite must
# be hermetic and unaffected by local overrides. Env vars still take
# precedence, so spawned processes are unaffected.
_TESTING = "pytest" in sys.modules


class Settings(BaseSettings):
    """Application settings."""

    model_config = SettingsConfigDict(
        env_file=None if _TESTING else ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    api_key: str = "change-me-please"
    host: str = "0.0.0.0"
    port: int = 8001
    config_file: str = "config.json"
    log_dir: str = "logs"
    start_port: int = 3500
    max_retries: int = 2
    # Maximum seconds to wait for a backend to log that it is listening
    # before the start attempt is killed and marked failed.
    instance_ready_timeout_s: float = 600.0
    log_buffer_size: int = 1000
    # C2: how many dead-instance log buffers to retain in memory (each is
    # log_buffer_size lines), and how long on-disk log files survive before
    # _cleanup_old_logs unlinks them (the newest file per (alias, instance_id)
    # is always kept regardless of age, so a multi-replica intent keeps one
    # post-mortem per replica). start_failure_log_tail_lines bounds the tail
    # attached to the structured start-failure response.
    retained_log_buffers: int = 20
    log_file_retention_s: float = 86400.0
    start_failure_log_tail_lines: int = 20
    models_dir: str = "./models"
    min_free_disk_gb: float = 2.0
    # When True, run Harbor/HF downloads in a worker process so the parent can
    # cancel on low disk. When False, run in-process (faster; required for unit
    # tests that mock _pull_harbor / _pull_huggingface).
    pull_use_subprocess: bool = True
    # How often to poll disk while a subprocess pull is in flight.
    pull_disk_poll_interval_s: float = 0.5
    # C4: throttle for pull-progress telemetry emission (seconds). The
    # parent's disk-poll loop doubles as the progress meter.
    pull_progress_interval_s: float = 5.0

    # Solar-control connection settings (WebSocket 2.0)
    # URL(s) to solar-control's host channel endpoint
    # Single: "ws://localhost:8000/ws/host-channel"
    # Multiple: "ws://dev:8000/ws/host-channel,ws://prod:8000/ws/host-channel"
    solar_control_url: str = ""  # Supports comma-separated URLs for multi-control
    # Human-readable host name (optional, for display in webui)
    host_name: str = ""
    ws_reconnect_delay: float = 1.0  # Initial reconnect delay in seconds
    ws_reconnect_max_delay: float = 30.0  # Maximum reconnect delay
    ws_ping_interval: float = 25.0  # Ping interval in seconds

    # Allow connecting to solar-control over HTTPS/WSS with invalid certificates
    insecure: bool = False

    # Harbor registry credentials (required for repo:// pulls)
    harbor_url: str = ""
    harbor_username: str = ""
    harbor_password: str = ""

    # HuggingFace Hub token (optional for public models, required for gated models)
    hf_token: str = ""

    # Resource reservations (S-034)
    # Default TTL applied when a reservation specifies neither ttl_seconds nor
    # expires_at. This is a *default*, not a cap — Solar Control may request a
    # longer-lived reservation by supplying its own ttl_seconds/expires_at.
    default_reservation_ttl_seconds: float = 86400.0  # 24 hours

    # Docker execution layer (S-022)
    jobs_dir: str = "./jobs"
    container_uid: int = 1000
    container_gid: int = 1000
    # HuggingFace cache directory shared across job containers.
    # Priority: HF_CACHE_DIR (env) → HF_HOME (env) → ~/.cache/huggingface
    hf_cache_dir: str = Field(
        default_factory=lambda: os.environ.get("HF_HOME")
        or str(Path.home() / ".cache" / "huggingface")
    )

    # SGLang backend (optional, NVIDIA hosts only). sglang_venv_path is the
    # virtualenv SGLang is installed into (the directory holding bin/sglang);
    # when empty the runner falls back to `sglang` on PATH, and when neither
    # resolves the host does not advertise the backend at all.
    sglang_venv_path: str = ""
    # Root for SGLang's file-backed prompt cache. Each instance gets its own
    # subdirectory under it; when empty the file storage backend is skipped.
    sglang_prompt_cache_dir: str = ""

    # vLLM backend (optional, NVIDIA hosts only). vllm_venv_path is the
    # virtualenv vLLM is installed into (the directory holding bin/vllm);
    # when empty the runner falls back to `vllm` on PATH, and when neither
    # resolves the host does not advertise the backend at all.
    vllm_venv_path: str = ""
    # Root for vLLM's KV offloading filesystem tier. Each instance gets its
    # own subdirectory under it, exported as VLLM_PROMPT_CACHE_DIR; when empty
    # the tier's root_dir must come from the instance config instead (the host
    # still cleans nothing, because it owns no directory).
    vllm_prompt_cache_dir: str = ""

    # whisper.cpp backend (optional, any host). whispercpp_binary is the
    # whisper-server executable; when empty the runner falls back to
    # `whisper-server` on PATH, and when neither resolves the host does not
    # advertise the backend at all.
    whispercpp_binary: str = ""
    # NeMo-Speech.cpp backend (optional, any host). nemo_speech_binary is the
    # nemo-speech executable; when empty the runner falls back to
    # `nemo-speech` on PATH, and when neither resolves the host does not
    # advertise the backend at all.
    nemo_speech_binary: str = ""
    # Total budget for one transcription forward from the audio shim to its child
    # runtime. Long recordings take far longer than aiohttp's 300 s default; the
    # control gateway's own route budget is route_total_timeout_s.
    audio_request_timeout_s: float = 1800.0

    # GPU telemetry override (dev/test only, L2): a JSON array of
    # {"index", "name", "total_gb", "used_gb"} describing the devices this
    # host advertises. Lets the test suite exercise the whole GPU-aware
    # chain (telemetry, placement, CUDA_VISIBLE_DEVICES enforcement) on
    # machines without NVIDIA hardware. Never set in production.
    gpu_telemetry_override: str = ""


settings = Settings()


def migrate_config_data(config_data: dict[str, Any]) -> dict[str, Any]:
    """Migrate legacy config data to new format.

    Adds backend_type to configs that don't have it (defaults to llamacpp).
    """
    if "backend_type" not in config_data:
        # Check if this looks like a llama.cpp config (has 'model' field for GGUF path)
        if "model" in config_data:
            config_data["backend_type"] = "llamacpp"
        # Check if this looks like a HuggingFace config (has 'model_id' field)
        elif "model_id" in config_data:
            # Default to causal, but could be classification if labels present
            if "labels" in config_data:
                config_data["backend_type"] = "huggingface_classification"
            else:
                config_data["backend_type"] = "huggingface_causal"
        else:
            # Default fallback to llamacpp
            config_data["backend_type"] = "llamacpp"

    return config_data


def resolve_model_source(model_source: str) -> str:
    """Resolve a model source URI to a filesystem path.

    Supported URIs:
    - local://<path>: Relative to settings.models_dir
    - local:///<path>: Absolute path (must be within settings.models_dir)

    Rejected URIs (must be pulled first):
    - repo://...
    - huggingface://...
    """
    if model_source.startswith(("repo://", "huggingface://")):
        raise ValueError(
            "Model must be resolved via POST /models/pull before instance creation. "
            "Use local:// or provide model/model_id path."
        )

    if not model_source.startswith("local://"):
        # Not a URI, return as is (could be a plain path)
        return model_source

    path_part = model_source[len("local://") :]
    models_dir = Path(settings.models_dir).resolve()

    if path_part.startswith("/"):
        # Absolute path local:///path
        resolved_path = Path(path_part).resolve()
    else:
        # Relative path local://path
        resolved_path = (models_dir / path_part).resolve()

    # Security check: must be within models_dir
    try:
        resolved_path.relative_to(models_dir)
    except ValueError:
        raise ValueError(
            f"Resolved path {resolved_path} is outside of MODELS_DIR ({models_dir})"
        )

    return str(resolved_path)


def _artifact_base_dir(config_data: dict[str, Any]) -> Path | None:
    """Return the directory a llama.cpp file pattern should resolve against.

    The pulled artifact directory recorded in the manifest is authoritative
    (it covers both ``repo://`` and ``huggingface://``). Falls back to the
    ``local://`` target and finally to whatever ``model`` already points at,
    so a pattern also works for hand-written instance configs.
    """
    # Imported lazily: models_manager imports this module for settings.
    from solar_host.models_manager import get_manifest_entry, repo_base_uri

    model_source = config_data.get("model_source")
    if model_source:
        entry = get_manifest_entry(repo_base_uri(model_source))
        if entry:
            return Path(entry.path)
        if model_source.startswith("local://"):
            local_path = Path(resolve_model_source(model_source))
            return local_path if local_path.is_dir() else local_path.parent

    model = config_data.get("model")
    if model:
        path = Path(model)
        return path if path.is_dir() else path.parent

    return None


def _resolve_llamacpp_file_patterns(config_data: dict[str, Any], strict: bool) -> None:
    """Resolve ``model_file`` and the non-absolute companion GGUF fields.

    ``model_file`` is a filename, relative path or glob that is looked up
    inside the pulled artifact; when it resolves it replaces ``model`` (which
    solar-control set to the artifact directory or an auto-selected GGUF).
    ``mmproj`` and ``spec_draft_model`` name a second file next to the model
    and are resolved the same way, in place.
    With *strict* off (config reload) an unresolvable pattern is logged and
    the recorded paths are kept, so a temporarily missing file does not drop
    the instance from config.json.
    """
    _resolve_sidecar_patterns(
        config_data, ("model_file",), ("mmproj", "spec_draft_model"), strict
    )


def _resolve_whispercpp_file_patterns(
    config_data: dict[str, Any], strict: bool
) -> None:
    """Resolve ``model_file`` inside the pulled artifact.

    A HuggingFace pull returns the snapshot directory, so the GGML file has to be
    selected from it. ``model_file`` is a filename, relative path or glob that
    replaces ``model`` when it resolves.
    """
    _resolve_sidecar_patterns(config_data, ("model_file",), (), strict)


def _resolve_nemospeech_file_patterns(
    config_data: dict[str, Any], strict: bool
) -> None:
    """Resolve the NeMo decoder and its optional sidecars in the artifact.

    ``model_file`` selects the decoder GGUF. ``encoder`` and ``diar_model`` name a
    second file next to it; a bare filename is resolved inside the artifact, an
    explicit path is used verbatim, exactly like llama.cpp's mmproj.
    """
    _resolve_sidecar_patterns(
        config_data,
        ("model_file",),
        ("encoder", "diar_model"),
        strict,
    )


def _resolve_sidecar_patterns(
    config_data: dict[str, Any],
    selectors: tuple[str, ...],
    sidecars: tuple[str, ...],
    strict: bool,
) -> None:
    """Resolve selector patterns to the model and bare sidecar filenames.

    Selectors always resolve against the artifact directory (``model`` is replaced
    when the selector resolves). Sidecars resolve only when they are not already an
    existing file, so an explicit path is used verbatim.
    """
    from solar_host.models_manager import resolve_model_file

    targets: list[tuple[str, str]] = []
    for field in selectors:
        value = config_data.get(field)
        if value and str(value).strip():
            targets.append(("model", str(value).strip()))
    for field in sidecars:
        value = config_data.get(field)
        if value and str(value).strip() and not Path(str(value).strip()).is_file():
            targets.append((field, str(value).strip()))
    if not targets:
        return

    base_dir = _artifact_base_dir(config_data)
    if base_dir is None or not base_dir.is_dir():
        message = (
            f"Cannot resolve model file pattern: no model directory found for "
            f"model_source={config_data.get('model_source')!r}"
        )
        if strict:
            raise ValueError(message)
        logger.warning("%s", message)
        return

    for field, pattern in targets:
        try:
            config_data[field] = str(resolve_model_file(base_dir, pattern))
        except (FileNotFoundError, ValueError) as exc:
            if strict:
                raise ValueError(f"Cannot resolve {field} pattern: {exc}") from exc
            logger.warning("Cannot resolve %s pattern: %s", field, exc)


def resolve_relative_decision_config(
    value: str, base_dir: Path
) -> tuple[Path | None, str | None]:
    """Resolve a relative ``decision_config`` inside *base_dir*.

    Returns the resolved path when *value* names an existing file inside
    *base_dir*, or ``(None, message)`` when the path escapes the directory or
    is not a file.
    """
    resolved_base = base_dir.resolve()
    resolved = (resolved_base / value).resolve()
    try:
        resolved.relative_to(resolved_base)
    except ValueError:
        return None, (
            "decision_config must stay inside the model directory: " f"{value!r}"
        )
    if not resolved.is_file():
        return None, f"Cannot resolve decision_config '{value}' inside {resolved_base}"
    return resolved, None


def _resolve_huggingface_decision_config(
    config_data: dict[str, Any], strict: bool
) -> None:
    """Resolve a relative ``decision_config`` against the model directory.

    The decision config override is commonly entered as a bare filename such as
    ``decision.json`` (the UI placeholder suggests it).  ``hf_server`` opens the
    path relative to the process cwd, so resolve it against the local model
    directory here, allowing explicit absolute paths verbatim.
    """
    value = config_data.get("decision_config")
    if not isinstance(value, str) or not value.strip():
        return
    value = value.strip()
    if Path(value).is_absolute():
        config_data["decision_config"] = value
        return

    base_dir: Path | None = None
    for key in ("model_id", "model_path"):
        candidate_model = config_data.get(key)
        if isinstance(candidate_model, str) and candidate_model:
            path = Path(candidate_model)
            if path.is_dir():
                base_dir = path
                break
    if base_dir is None:
        base_dir = _artifact_base_dir(config_data)
    if base_dir is None or not base_dir.is_dir():
        message = (
            "Cannot resolve relative decision_config "
            f"'{value}': no local model directory found"
        )
        if strict:
            raise ValueError(message)
        logger.warning("%s", message)
        return

    resolved, reason = resolve_relative_decision_config(value, base_dir)
    if resolved is None:
        message = reason or f"Cannot resolve decision_config '{value}'"
        if strict:
            raise ValueError(message)
        logger.warning("%s", message)
        return
    config_data["decision_config"] = str(resolved)


def parse_instance_config(config_data: dict[str, Any], strict: bool = True) -> Any:
    """Parse config data into the appropriate config type based on backend_type."""
    # Migrate first
    config_data = migrate_config_data(config_data)

    backend_type = config_data.get("backend_type", "llamacpp")

    # Resolve model_source if present, but only when no explicit model/model_id
    # was provided (solar-control resolves model_source and sets model/model_id
    # before proxying; skip resolution in that case to avoid redundant validation
    # and preserve the original model_source URI for cross-host operations).
    model_source = config_data.get("model_source")
    if (
        model_source
        and not config_data.get("model")
        and not config_data.get("model_id")
        and not config_data.get("model_path")
    ):
        resolved_path = resolve_model_source(model_source)
        if backend_type in ("llamacpp", "whispercpp", "nemospeech"):
            # GGML runtimes take a single model path (a file, or a directory
            # whose file is selected by model_file).
            config_data["model"] = resolved_path
        elif backend_type in ("sglang", "vllm"):
            # Both CUDA engines take the model directory as a path argument.
            config_data["model_path"] = resolved_path
        else:
            # All HuggingFace types use model_id
            config_data["model_id"] = resolved_path

    if backend_type == "llamacpp":
        _resolve_llamacpp_file_patterns(config_data, strict)
        return LlamaCppConfig(**config_data)
    elif backend_type == "whispercpp":
        _resolve_whispercpp_file_patterns(config_data, strict)
        return WhisperCppConfig(**config_data)
    elif backend_type == "nemospeech":
        _resolve_nemospeech_file_patterns(config_data, strict)
        return NemoSpeechConfig(**config_data)
    elif backend_type == "huggingface_causal":
        return HuggingFaceCausalConfig(**config_data)
    elif backend_type == "huggingface_classification":
        return HuggingFaceClassificationConfig(**config_data)
    elif backend_type == "huggingface_embedding":
        return HuggingFaceEmbeddingConfig(**config_data)
    elif backend_type == "huggingface_vision":
        return HuggingFaceVisionConfig(**config_data)
    elif backend_type == "huggingface_audio":
        return HuggingFaceAudioConfig(**config_data)
    elif backend_type == "huggingface_decision":
        _resolve_huggingface_decision_config(config_data, strict)
        return HuggingFaceDecisionConfig(**config_data)
    elif backend_type == "sglang":
        return SglangConfig(**config_data)
    elif backend_type == "vllm":
        return VllmConfig(**config_data)
    else:
        raise ValueError(f"Unknown backend_type: {backend_type!r}")


class ConfigManager:
    """Manages instance configurations and persistence.

    All public methods are protected by a threading lock so the instance
    dict and on-disk config.json stay consistent across the asyncio event
    loop thread and background log-reader threads.
    """

    def __init__(self, config_file: str | None = None):
        self._lock = threading.Lock()
        self.config_file = Path(config_file or settings.config_file)
        self.instances: dict[str, Instance] = {}
        self.roles: list[str] = ["inference"]
        self.load()

    def load(self):
        """Load configuration from disk with backward compatibility."""
        with self._lock:
            self._load_unlocked()

    def _load_unlocked(self):
        if self.config_file.exists():
            try:
                with open(self.config_file, "r") as f:
                    data = json.load(f)
                    self.roles = data.get("roles", ["inference"])
                    self.instances = {}
                    for instance_data in data.get("instances", []):
                        try:
                            if "config" in instance_data:
                                instance_data["config"] = migrate_config_data(
                                    instance_data["config"]
                                )
                            config = parse_instance_config(
                                instance_data.get("config", {}), strict=False
                            )
                            instance_data_copy = instance_data.copy()
                            instance_data_copy["config"] = config
                            instance = Instance(**instance_data_copy)
                            self.instances[instance.id] = instance
                        except Exception as e:  # noqa: BLE001
                            logger.warning("Skipping instance during load: %s", e)
                            continue
            except Exception as e:  # noqa: BLE001
                logger.error("Error loading config: %s", e)
                self.instances = {}
        else:
            self.instances = {}

    def _save_unlocked(self):
        """Write config to disk atomically (tmp + os.replace)."""
        try:
            data = {
                "roles": self.roles,
                "instances": [
                    instance.model_dump(mode="json")
                    for instance in self.instances.values()
                ],
            }
            self.config_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.config_file.with_suffix(".json.tmp")
            with open(tmp, "w") as f:
                json.dump(data, f, indent=2, default=str)
            os.replace(tmp, self.config_file)
        except Exception as e:  # noqa: BLE001
            logger.error("Error saving config: %s", e)

    def save(self):
        """Save configuration to disk (thread-safe)."""
        with self._lock:
            self._save_unlocked()

    def add_instance(self, instance: Instance):
        """Add a new instance."""
        with self._lock:
            self.instances[instance.id] = instance
            self._save_unlocked()

    def update_instance(self, instance_id: str, instance: Instance):
        """Update an existing instance."""
        with self._lock:
            if instance_id in self.instances:
                self.instances[instance_id] = instance
                self._save_unlocked()

    def update_instance_runtime(self, instance_id: str, **kwargs):
        """Update ephemeral runtime fields for an instance (no disk write)."""
        with self._lock:
            instance = self.instances.get(instance_id)
            if not instance:
                return
            if "busy" in kwargs:
                instance.busy = bool(kwargs["busy"])
            if "prefill_progress" in kwargs:
                instance.prefill_progress = kwargs["prefill_progress"]
            if "active_slots" in kwargs:
                instance.active_slots = int(kwargs["active_slots"])

    def remove_instance(self, instance_id: str):
        """Remove an instance."""
        with self._lock:
            if instance_id in self.instances:
                del self.instances[instance_id]
                self._save_unlocked()

    def get_instance(self, instance_id: str) -> Instance | None:
        """Get an instance by ID."""
        with self._lock:
            return self.instances.get(instance_id)

    def get_all_instances(self) -> list[Instance]:
        """Get all instances."""
        with self._lock:
            return list(self.instances.values())

    def get_running_instances(self) -> list[Instance]:
        """Get all running instances."""
        with self._lock:
            return [
                instance
                for instance in self.instances.values()
                if instance.status == InstanceStatus.RUNNING
            ]


# Global config manager instance
config_manager = ConfigManager()
