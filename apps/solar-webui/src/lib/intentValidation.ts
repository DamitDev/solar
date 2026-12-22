/**
 * Client-side shape validation for intent submission (spec deployment-intent.md §4.7).
 *
 * The server stays authoritative — this mirrors the same rules so the form can
 * surface inline errors before submitting.
 */

import { IntentCreateRequest } from '@/api/types';
import { DEVICE_OPTIONS } from '@/lib/backendConfig';

export interface IntentFieldError {
  field: string;
  message: string;
}

export const INTENT_BACKEND_TYPES = [
  'llamacpp',
  'huggingface_causal',
  'huggingface_classification',
  'huggingface_embedding',
  'huggingface_vision',
  'huggingface_audio',
  'huggingface_decision',
  'whispercpp',
  'nemospeech',
  'sglang',
  'vllm',
] as const;

export const INTENT_PRIORITIES = ['production', 'staging', 'ephemeral'] as const;
export const INTENT_STRATEGIES = ['rolling', 'immediate'] as const;

/**
 * C3: the canonical accelerator tokens, mirroring the server's
 * VALID_GPU_TYPES. The server stays authoritative and normalizes on save;
 * this exists so the form can reject an unknown token before the round trip.
 */
export const VALID_GPU_TYPES = ['nvidia_cuda', 'apple_mps', 'cpu'] as const;

/**
 * Accepted aliases, mirroring the server's GPU_TYPE_ALIASES. Keys are matched
 * after case-folding and unifying `-`/`_`, so only one spelling is listed.
 */
export const GPU_TYPE_ALIASES: Record<string, string> = {
  nvidia: 'nvidia_cuda',
  cuda: 'nvidia_cuda',
  mps: 'apple_mps',
  metal: 'apple_mps',
  apple: 'apple_mps',
  none: 'cpu',
};

const gpuToken = (value: string) => value.trim().toLowerCase().replace(/-/g, '_');

/** C3: normalize a gpu_type token (alias -> canonical) or return null when unknown. */
export function normalizeGpuType(value: string | null | undefined): string | null {
  if (!value) return null;
  const token = gpuToken(value);
  if (!token) return null;
  if ((VALID_GPU_TYPES as readonly string[]).includes(token)) return token;
  return GPU_TYPE_ALIASES[token] ?? null;
}

/** Fields that must NOT appear inside `backend` — they are server-derived (§4.7). */
export const FORBIDDEN_BACKEND_FIELDS = ['alias', 'model_source', 'host', 'port', 'api_key', 'model_path'];

/** SGLang only runs on CUDA, mirroring the server's SGLANG_GPU_TYPE. */
export const SGLANG_GPU_TYPE = 'nvidia_cuda';

/** vLLM only runs on CUDA, mirroring the server's VLLM_GPU_TYPE. */
export const VLLM_GPU_TYPE = 'nvidia_cuda';

/** CLI flags solar-host derives itself, mirroring RESERVED_SGLANG_ARGS. */
export const RESERVED_SGLANG_ARGS = ['--host', '--port', '--api-key', '--model-path', '--served-model-name'];

/** CLI flags solar-host derives itself, mirroring RESERVED_VLLM_ARGS. */
export const RESERVED_VLLM_ARGS = [
  '--host',
  '--port',
  '--api-key',
  '--model',
  '--served-model-name',
  '--enable-prompt-tokens-details',
  '--no-enable-prompt-tokens-details',
  '--disable-log-stats',
];

/**
 * Backend fields only SGLang accepts, mirroring the server's `_SGLANG_FIELDS`
 * minus `dtype`/`trust_remote_code`, which HuggingFace shares.
 */
export const SGLANG_ONLY_FIELDS = [
  'tp_size',
  'dp_size',
  'context_length',
  'mem_fraction_static',
  'chunked_prefill_size',
  'max_running_requests',
  'cuda_graph_max_bs',
  'cuda_graph_max_bs_decode',
  'swa_full_tokens_ratio',
  'quantization',
  'kv_cache_dtype',
  'moe_runner_backend',
  'speculative_algorithm',
  'enable_hierarchical_cache',
  'hicache_ratio',
  'hicache_mem_layout',
  'hicache_io_backend',
  'hicache_storage_backend',
  'hicache_storage_backend_extra_config',
  'hicache_storage_prefetch_policy',
  'extra_args',
  'extra_env',
];

/**
 * Backend fields only vLLM accepts, mirroring the server's `_VLLM_FIELDS`
 * minus `dtype`/`trust_remote_code`, which the other backends share.
 */
export const VLLM_ONLY_FIELDS = [
  'tensor_parallel_size',
  'pipeline_parallel_size',
  'max_model_len',
  'gpu_memory_utilization',
  'max_num_seqs',
  'max_num_batched_tokens',
  'quantization',
  'kv_cache_dtype',
  'moe_backend',
  'enforce_eager',
  'enable_prefix_caching',
  'speculative_config',
  'tool_call_parser',
  'reasoning_parser',
  'enable_auto_tool_choice',
  'extra_args',
  'extra_env',
];

/**
 * The accelerator each `device` demands, mirroring the server's
 * `_DEVICE_TO_GPU_TYPE`. `auto` and `cpu` are absent because they constrain
 * no placement.
 */
const DEVICE_TO_GPU_TYPE: Record<string, string> = {
  cuda: 'nvidia_cuda',
  mps: 'apple_mps',
};

/**
 * whisper.cpp has no GPU device: `--no-gpu` is its only device flag, so the
 * server accepts `auto` and `cpu` only.
 */
const WHISPERCPP_DEVICES = ['auto', 'cpu'] as const;

/**
 * NeMo-Speech.cpp runs on CPU or CUDA and takes `auto` to detect the host.
 */
const NEMOSPEECH_DEVICES = ['auto', 'cpu', 'cuda'] as const;

const MODEL_SOURCE_RE = /^(repo|huggingface|local):\/\//;

/**
 * Backend keys an edit carries over from the stored spec unchanged, mirroring
 * the server's `_unchanged_backend_fields`.
 *
 * The server exempts these from its field-ownership table so that an intent
 * stored before a rule was tightened stays editable — every update replays the
 * full spec, so it would otherwise fail on a field the user never touched.
 * Values are compared with `===`, which is exact for `device`, the only field
 * the client consults this for.
 */
export function unchangedBackendFields(
  backend: Record<string, any> | null | undefined,
  currentBackend: Record<string, any> | null | undefined,
): string[] {
  if (!backend || !currentBackend) return [];
  // A backend_type change re-homes every field, so nothing is grandfathered.
  if (backend.backend_type !== currentBackend.backend_type) return [];
  return Object.keys(backend).filter((key) => key in currentBackend && currentBackend[key] === backend[key]);
}

/**
 * Mirror the server's `_validate_device` (§4.7).
 *
 * `device` is a HuggingFace-only contract — llama.cpp selects its device
 * through `devices`/`n_gpu_layers`/`ot` — and its value must not contradict an
 * explicitly chosen `placement.gpu_type`. Both are hard 422s, so the reported
 * "mps plus an NVIDIA host" case need not cost a round trip. One bad value
 * yields one message, matching the server's early returns.
 */
/**
 * Mirror the server's multi-GPU rules: the split flags belong to llama.cpp,
 * and `tensor_split` must parse as numbers.
 *
 * llama.cpp reads the list with strtod and silently treats an unparseable
 * entry as 0.0 — the whole model then loads onto one GPU instead of failing,
 * so a typo is worth catching in the form.
 */
function validateMultiGpu(backend: Record<string, any>): IntentFieldError[] {
  const errors: IntentFieldError[] = [];
  const isLlamaCpp = backend.backend_type === 'llamacpp';

  for (const field of ['devices', 'split_mode', 'tensor_split', 'main_gpu']) {
    const value = backend[field];
    if (value === undefined || value === null || value === '') continue;
    if (!isLlamaCpp) {
      errors.push({
        field: `backend.${field}`,
        message: `${field} is only supported for the llama.cpp backend`,
      });
    }
  }

  const tensorSplit = backend.tensor_split;
  if (isLlamaCpp && typeof tensorSplit === 'string' && tensorSplit.trim()) {
    for (const part of tensorSplit.split(',')) {
      const trimmed = part.trim();
      if (!trimmed) continue;
      const proportion = Number(trimmed);
      if (!Number.isFinite(proportion)) {
        errors.push({
          field: 'backend.tensor_split',
          message: `tensor_split must be comma-separated numbers, got '${trimmed}'`,
        });
        break;
      }
      if (proportion < 0) {
        errors.push({
          field: 'backend.tensor_split',
          message: 'tensor_split proportions must not be negative',
        });
        break;
      }
    }
  }

  return errors;
}

/**
 * The shared CUDA-only contract (SGLang, vLLM): the NVIDIA-only placement
 * contract and the `extra_args`/`extra_env` escape hatches.
 *
 * The form pins `placement.gpu_type` for these backends, so a contradiction
 * here means the user changed the backend after the fact — worth saying
 * plainly rather than as a 422 from the server.
 */
function validateCudaOnlyContract(
  backend: Record<string, any>,
  placement: IntentCreateRequest['placement'],
  engine: string,
  gpuTypeToken: string,
  reservedArgs: readonly string[],
): IntentFieldError[] {
  const errors: IntentFieldError[] = [];

  const gpuType = placement?.gpu_type;
  const canonical = gpuType ? (normalizeGpuType(gpuType) ?? gpuType) : null;
  if (canonical && canonical !== gpuTypeToken) {
    errors.push({
      field: 'placement.gpu_type',
      message: `the ${engine} backend requires gpu_type '${gpuTypeToken}', but placement.gpu_type is '${canonical}'`,
    });
  }

  const extraArgs = backend.extra_args;
  if (extraArgs !== undefined && extraArgs !== null) {
    if (!Array.isArray(extraArgs) || extraArgs.some((a) => typeof a !== 'string' || !a.trim())) {
      errors.push({ field: 'backend.extra_args', message: 'Every extra argument must be a non-empty string' });
    } else {
      for (const arg of extraArgs) {
        const flag = arg.trim().split('=')[0];
        if (reservedArgs.includes(flag)) {
          errors.push({
            field: 'backend.extra_args',
            message: `'${flag}' is managed by solar-host and must not be set through extra args`,
          });
        }
      }
    }
  }

  const extraEnv = backend.extra_env;
  if (extraEnv !== undefined && extraEnv !== null) {
    const isFlatMap =
      typeof extraEnv === 'object' &&
      !Array.isArray(extraEnv) &&
      Object.entries(extraEnv).every(([k, v]) => k.trim() && typeof v === 'string');
    if (!isFlatMap) {
      errors.push({ field: 'backend.extra_env', message: 'Every environment entry must be NAME=value with a name' });
    }
  }

  return errors;
}

/**
 * Mirror the server's `_validate_sglang`: the CUDA-only contract.
 */
function validateSglang(backend: Record<string, any>, placement: IntentCreateRequest['placement']): IntentFieldError[] {
  if (backend.backend_type !== 'sglang') return [];
  return validateCudaOnlyContract(backend, placement, 'sglang', SGLANG_GPU_TYPE, RESERVED_SGLANG_ARGS);
}

/**
 * Mirror the server's `_validate_vllm`: the CUDA-only contract, against
 * vLLM's own reserved-flag set.
 */
function validateVllm(backend: Record<string, any>, placement: IntentCreateRequest['placement']): IntentFieldError[] {
  if (backend.backend_type !== 'vllm') return [];
  return validateCudaOnlyContract(backend, placement, 'vllm', VLLM_GPU_TYPE, RESERVED_VLLM_ARGS);
}

/** Every backend that owns *field*, mirroring the server's owner table. */
function cudaFieldOwners(field: string): string[] {
  const owners: string[] = [];
  if (SGLANG_ONLY_FIELDS.includes(field)) owners.push('sglang');
  if (VLLM_ONLY_FIELDS.includes(field)) owners.push('vllm');
  return owners;
}

/** 'the sglang backend' / 'the sglang or vllm backends'. */
function describeOwners(owners: readonly string[]): string {
  return owners.length === 1 ? `the ${owners[0]} backend` : `the ${owners.join(' or ')} backends`;
}

/**
 * Mirror the server's field-ownership rule for the CUDA engines: a field
 * owned by SGLang, vLLM or both is rejected on every backend that does not
 * own it.
 *
 * Ownership is many-to-many — `extra_args`, `extra_env`, `quantization` and
 * `kv_cache_dtype` belong to both engines — so a per-engine check would
 * reject a valid intent built for the sibling backend.
 */
function validateCudaEngineFieldOwnership(
  backend: Record<string, any>,
  unchanged: readonly string[],
): IntentFieldError[] {
  const errors: IntentFieldError[] = [];
  const backendType = backend.backend_type;

  for (const field of new Set([...SGLANG_ONLY_FIELDS, ...VLLM_ONLY_FIELDS])) {
    const value = backend[field];
    if (value === undefined || value === null || value === '' || value === false) continue;
    if (Array.isArray(value) && value.length === 0) continue;
    if (unchanged.includes(field)) continue;
    const owners = cudaFieldOwners(field);
    if (owners.includes(backendType)) continue;
    errors.push({ field: `backend.${field}`, message: `${field} is only supported for ${describeOwners(owners)}` });
  }

  return errors;
}

function validateDevice(
  backend: Record<string, any>,
  placement: IntentCreateRequest['placement'],
  unchanged: readonly string[],
): IntentFieldError[] {
  const device = backend.device;
  if (device === undefined || device === null) return [];

  if (backend.backend_type === 'llamacpp') {
    // The server grandfathers a device an edit carried over untouched, so
    // flagging it here would block a save the server would have accepted.
    if (unchanged.includes('device')) return [];
    return [
      {
        field: 'backend.device',
        message:
          'device is only supported for huggingface_* backends; llama.cpp device selection is devices/n_gpu_layers/ot',
      },
    ];
  }

  if (backend.backend_type === 'whispercpp') {
    // The server rejects every other value: --no-gpu is whisper.cpp's only
    // device flag.
    if (!(WHISPERCPP_DEVICES as readonly string[]).includes(device)) {
      return [
        {
          field: 'backend.device',
          message: 'whisper.cpp device must be auto or cpu; --no-gpu is its only device flag',
        },
      ];
    }
    return [];
  }

  if (backend.backend_type === 'nemospeech') {
    if (!(NEMOSPEECH_DEVICES as readonly string[]).includes(device)) {
      return [
        {
          field: 'backend.device',
          message: 'NeMo-Speech device must be auto, cpu or cuda',
        },
      ];
    }
    // cuda is valid vocabulary but the scheduler must land the instance on
    // an NVIDIA host; an absent gpu_type is not a wildcard here. A concrete
    // non-NVIDIA value falls through to the generic contradiction check.
    if (device === 'cuda') {
      const gpuType = placement?.gpu_type;
      const canonical = gpuType ? (normalizeGpuType(gpuType) ?? gpuType) : null;
      if (!canonical) {
        return [
          {
            field: 'backend.device',
            message: "device 'cuda' requires gpu_type 'nvidia_cuda', but the placement carries no gpu_type",
          },
        ];
      }
    }
  }

  if (!DEVICE_OPTIONS.includes(device)) {
    return [
      {
        field: 'backend.device',
        message: `'${device}' is not a valid device. Must be one of: ${[...DEVICE_OPTIONS].sort().join(', ')}`,
      },
    ];
  }

  // The server canonicalizes placement before it runs this check, so an alias
  // spelling such as gpu_type 'mps' has to be resolved here too — comparing
  // the raw token would let the contradiction through.
  const gpuType = placement?.gpu_type;
  const canonical = gpuType ? (normalizeGpuType(gpuType) ?? gpuType) : null;
  const required = DEVICE_TO_GPU_TYPE[device];
  if (required && canonical && canonical !== required) {
    return [
      {
        field: 'backend.device',
        message: `device '${device}' requires gpu_type '${required}', but placement.gpu_type is '${canonical}'`,
      },
    ];
  }
  return [];
}

/**
 * S-058: mirror the server's `derive_gpu_count` — the GPU count the
 * backend implies: sglang `tp_size`; vllm `tensor_parallel_size` ×
 * `pipeline_parallel_size`; llama.cpp `devices` list length or
 * the `tensor_split` count when devices is absent.
 */
function deriveGpuCount(backend: Record<string, any>): number | null {
  if (!backend || typeof backend !== 'object') return null;
  const backendType = backend.backend_type;
  if (backendType === 'sglang') {
    const tpSize = backend.tp_size;
    if (Number.isInteger(tpSize) && tpSize >= 1) return tpSize;
    return null;
  }
  if (backendType === 'vllm') {
    const tpSize = backend.tensor_parallel_size ?? null;
    const ppSize = backend.pipeline_parallel_size ?? null;
    if (tpSize === null && ppSize === null) return null;
    // Mirrors the server: an out-of-range dimension is no signal at all.
    const dimension = (v: number | null) => v === null || (Number.isInteger(v) && v >= 1);
    if (!dimension(tpSize) || !dimension(ppSize)) return null;
    return (tpSize ?? 1) * (ppSize ?? 1);
  }
  if (backendType === 'llamacpp') {
    const devices = backend.devices;
    if (typeof devices === 'string' && devices.trim()) {
      const parts = devices.split(',').filter((p) => p.trim());
      if (parts.length > 0) return parts.length;
    }
    const tensorSplit = backend.tensor_split;
    if (typeof tensorSplit === 'string' && tensorSplit.trim()) {
      const parts = tensorSplit.split(',').filter((p) => p.trim());
      if (parts.length > 0) return parts.length;
    }
  }
  return null;
}

/** Device-name suffix of a llama.cpp `devices` entry ('CUDA0' → suffix 0).
 * Entries without a numeric suffix ('none', and anything non-CUDA) do not
 * match and stay legal — they never index a visible device.
 */
const DEVICE_NAME_RE = /^([A-Za-z]+)(\d+)$/;

/** The vLLM field(s) that implied a GPU count, for the disagreement message. */
function vllmCountHint(backend: Record<string, any>): string {
  const hasTp = backend.tensor_parallel_size !== undefined && backend.tensor_parallel_size !== null;
  const hasPp = backend.pipeline_parallel_size !== undefined && backend.pipeline_parallel_size !== null;
  if (hasTp && hasPp) return 'backend.tensor_parallel_size × backend.pipeline_parallel_size';
  if (hasTp) return 'backend.tensor_parallel_size';
  return 'backend.pipeline_parallel_size';
}

/**
 * S-058: mirror the server's `_validate_gpu_device_positions`.
 *
 * After `CUDA_VISIBLE_DEVICES` the child process only ever sees
 * CUDA0..CUDA(n-1), so a `devices` entry or `main_gpu` at or beyond the
 * resolved `gpu_count` names a device that does not exist in the process.
 * Fields an edit carries over unchanged are skipped via `unchanged`,
 * matching the server's grandfathering.
 */
function validateGpuDevicePositions(
  backend: Record<string, any>,
  resolvedGpuCount: number,
  unchanged: readonly string[],
): IntentFieldError[] {
  const errors: IntentFieldError[] = [];
  if (backend?.backend_type !== 'llamacpp' || resolvedGpuCount < 1) return errors;
  const upper = resolvedGpuCount - 1;

  const devices = backend.devices;
  if (typeof devices === 'string' && devices.trim() && !unchanged.includes('devices')) {
    for (const part of devices.split(',')) {
      const trimmed = part.trim();
      if (!trimmed) continue;
      const m = DEVICE_NAME_RE.exec(trimmed);
      if (!m) continue; // 'none' and other non-CUDA tokens stay legal
      if (Number(m[2]) > upper) {
        errors.push({
          field: 'backend.devices',
          message: `devices entry '${trimmed}' is out of range — device flags are positions within the chosen set (0..${upper}); physical ids are not selectable`,
        });
        break;
      }
    }
  }

  const mainGpu = backend.main_gpu;
  if (Number.isInteger(mainGpu) && mainGpu > upper && !unchanged.includes('main_gpu')) {
    errors.push({
      field: 'backend.main_gpu',
      message: `main_gpu ${mainGpu} is out of range — device flags are positions within the chosen set (0..${upper}); physical ids are not selectable`,
    });
  }

  return errors;
}

/**
 * Mirror the server's field-ownership rule for decision fields:
 * `decision_config` belongs only to `huggingface_decision`, and decision
 * configs carry no `max_length` (questions are bounded by their own contract).
 */
function validateDecisionFieldOwnership(
  backend: Record<string, any>,
  unchanged: readonly string[],
): IntentFieldError[] {
  const errors: IntentFieldError[] = [];
  const backendType = backend.backend_type;
  const decisionConfig = backend.decision_config;
  if (
    decisionConfig !== undefined &&
    decisionConfig !== null &&
    backendType !== 'huggingface_decision' &&
    !unchanged.includes('decision_config')
  ) {
    errors.push({
      field: 'backend.decision_config',
      message: 'decision_config is only supported for the huggingface_decision backend',
    });
  }

  const maxLength = backend.max_length;
  if (
    backendType === 'huggingface_decision' &&
    maxLength !== undefined &&
    maxLength !== null &&
    !unchanged.includes('max_length')
  ) {
    errors.push({
      field: 'backend.max_length',
      message: 'max_length is not supported for the huggingface_decision backend',
    });
  }
  return errors;
}

export function validateIntentRequest(
  req: IntentCreateRequest,
  unchangedFields: readonly string[] = [],
): IntentFieldError[] {
  const errors: IntentFieldError[] = [];

  if (!req.alias || !req.alias.trim()) {
    errors.push({ field: 'alias', message: 'Alias is required' });
  }

  const source = req.model_source || '';
  if (!source) {
    errors.push({ field: 'model_source', message: 'Model source is required' });
  } else if (/^https?:\/\//i.test(source)) {
    errors.push({ field: 'model_source', message: 'Unsupported scheme — use repo://, huggingface:// or local://' });
  } else if (!MODEL_SOURCE_RE.test(source)) {
    errors.push({
      field: 'model_source',
      message: 'Model source must be a repo://, huggingface:// or local:// URI',
    });
  }

  if (req.replicas !== undefined) {
    if (!Number.isInteger(req.replicas) || req.replicas < 0) {
      errors.push({ field: 'replicas', message: 'Replicas must be an integer >= 0' });
    }
  }

  if (req.priority !== undefined && !(INTENT_PRIORITIES as readonly string[]).includes(req.priority)) {
    errors.push({ field: 'priority', message: 'Priority must be production, staging or ephemeral' });
  }

  if (req.strategy !== undefined && !(INTENT_STRATEGIES as readonly string[]).includes(req.strategy)) {
    errors.push({ field: 'strategy', message: 'Strategy must be rolling or immediate' });
  }

  if (!req.backend || typeof req.backend !== 'object') {
    errors.push({ field: 'backend', message: 'Backend configuration is required' });
  } else {
    const backendType = req.backend.backend_type;
    if (!(INTENT_BACKEND_TYPES as readonly string[]).includes(backendType)) {
      errors.push({ field: 'backend', message: `Unsupported backend type '${backendType ?? ''}'` });
    }
    for (const forbidden of FORBIDDEN_BACKEND_FIELDS) {
      if (forbidden in req.backend) {
        errors.push({
          field: 'backend',
          message: `Field '${forbidden}' is not allowed in backend — it is derived from the intent`,
        });
      }
    }

    const modelFile = req.backend.model_file;
    const modelFileAllowed = backendType === 'llamacpp' || backendType === 'whispercpp' || backendType === 'nemospeech';
    if (modelFile && !modelFileAllowed) {
      errors.push({
        field: 'backend.model_file',
        message: 'Model file selection is only available for the llama.cpp, whisper.cpp and NeMo-Speech backends',
      });
    }

    // A pull source returns the snapshot directory, and a directory model needs a
    // file selected from it; the server rejects a whisper.cpp/NeMo-Speech pull
    // without model_file, so catch it here instead of as a 422 round trip.
    const pullSource = source.startsWith('repo://') || source.startsWith('huggingface://');
    if (
      !modelFile &&
      (backendType === 'whispercpp' || backendType === 'nemospeech') &&
      pullSource &&
      !unchangedFields.includes('model_file')
    ) {
      errors.push({
        field: 'backend.model_file',
        message: 'model_file is required when the source is a pull; the pull returns a directory',
      });
    }

    // The host's NemoSpeechConfig.check_diarizer rejects diarization without a
    // diarizer model, so a ticked box with an empty selector is a 422 round
    // trip; say it here instead. A flag an edit carries over untouched is
    // grandfathered the same way the pull-source model_file rule is: the missing
    // diarizer has no key to compare, so only the flag can identify a stored
    // intent that predates the rule.
    const diarModel = req.backend.diar_model;
    if (
      backendType === 'nemospeech' &&
      req.backend.diarize &&
      !(typeof diarModel === 'string' && diarModel.trim()) &&
      !unchangedFields.includes('diarize')
    ) {
      errors.push({
        field: 'backend.diar_model',
        message: 'a diarizer model is required for diarization',
      });
    }

    const specType = req.backend.spec_type;
    const draftModel = req.backend.spec_draft_model;
    if (specType && backendType !== 'llamacpp') {
      errors.push({
        field: 'backend.spec_type',
        message: 'Speculative decoding is only available for the llama.cpp backend',
      });
    } else if (specType === 'draft-dspark' && (typeof draftModel !== 'string' || !draftModel.trim())) {
      errors.push({
        field: 'backend.spec_draft_model',
        message: 'DSpark speculative decoding needs a draft model — give a filename, path or glob',
      });
    }

    const filters = req.backend.file_filters;
    if (filters !== undefined && filters !== null) {
      if (!Array.isArray(filters) || filters.some((f) => typeof f !== 'string' || !f.trim())) {
        errors.push({ field: 'backend.file_filters', message: 'Every download filter must be a non-empty pattern' });
      } else if (filters.length > 0 && !source.startsWith('huggingface://')) {
        errors.push({
          field: 'backend.file_filters',
          message: 'Download filters only apply to huggingface:// model sources',
        });
      }
    }

    errors.push(...validateMultiGpu(req.backend));
    errors.push(...validateDevice(req.backend, req.placement, unchangedFields));
    errors.push(...validateCudaEngineFieldOwnership(req.backend, unchangedFields));
    errors.push(...validateDecisionFieldOwnership(req.backend, unchangedFields));
    errors.push(...validateSglang(req.backend, req.placement));
    errors.push(...validateVllm(req.backend, req.placement));
  }

  if (req.placement?.roles !== undefined && req.placement.roles.length === 0) {
    errors.push({ field: 'placement.roles', message: 'Placement roles must not be empty' });
  }

  // C3: a gpu_type the server does not know is a 422; catching it here names
  // the accepted values instead of leaving the user to guess from a rejection.
  const gpuType = req.placement?.gpu_type;
  if (gpuType && normalizeGpuType(gpuType) === null) {
    errors.push({
      field: 'placement.gpu_type',
      message: `Unknown GPU type '${gpuType}' — use one of: ${VALID_GPU_TYPES.join(', ')}`,
    });
  }

  const allow = req.placement?.host_allow ?? [];
  const deny = req.placement?.host_deny ?? [];
  const contradictory = allow.filter((h) => deny.includes(h));
  if (contradictory.length > 0) {
    errors.push({
      field: 'placement.host_allow',
      message: `Host${contradictory.length > 1 ? 's' : ''} both allowed and denied: ${contradictory.join(', ')}`,
    });
  }

  // S-058: resources.gpu_count mirrors the server's `_validate_gpu_count`:
  // an integer >= 1 that must agree with the backend-derived count;
  // HuggingFace backends stay single-GPU.
  const resources = req.resources ?? {};
  const explicitGpuCount = resources.gpu_count;
  let gpuCountError = false;
  if (explicitGpuCount !== undefined && explicitGpuCount !== null) {
    if (!Number.isInteger(explicitGpuCount) || explicitGpuCount < 1) {
      errors.push({ field: 'resources.gpu_count', message: 'gpu_count must be an integer >= 1' });
      gpuCountError = true;
    } else {
      const derived = deriveGpuCount(req.backend);
      if (derived !== null && explicitGpuCount !== derived) {
        const backendType = req.backend?.backend_type;
        const hint =
          backendType === 'sglang'
            ? 'backend.tp_size'
            : backendType === 'vllm'
              ? vllmCountHint(req.backend)
              : backendType === 'llamacpp'
                ? 'backend.devices'
                : 'backend';
        errors.push({
          field: 'resources.gpu_count',
          message: `resources.gpu_count is ${explicitGpuCount} but ${hint} implies ${derived} — they must agree`,
        });
        // The server skips the position check on any gpu_count error —
        // an unresolved/contested range makes the check meaningless.
        gpuCountError = true;
      }
      const singleGpuBackend = String(req.backend?.backend_type ?? '');
      const ggmlSingleGpu = singleGpuBackend === 'whispercpp' || singleGpuBackend === 'nemospeech';
      if ((singleGpuBackend.startsWith('huggingface') || ggmlSingleGpu) && explicitGpuCount > 1) {
        errors.push({
          field: 'resources.gpu_count',
          message: ggmlSingleGpu
            ? 'whisper.cpp and NeMo-Speech.cpp stay single-GPU - gpu_count must be 1'
            : 'HuggingFace backends stay single-GPU — gpu_count must be 1',
        });
      }
    }
  }

  // S-058: llama.cpp device flags are positions within the chosen set —
  // mirror the server's `_validate_gpu_device_positions`, which skips the
  // check when gpu_count validation already failed (unknown range).
  if (!gpuCountError && req.backend) {
    errors.push(
      ...validateGpuDevicePositions(req.backend, explicitGpuCount ?? deriveGpuCount(req.backend) ?? 1, unchangedFields),
    );
  }

  return errors;
}

/** Defensively strip forbidden server-derived fields before submit (§4.7). */
export function sanitizeIntentBackend(backend: Record<string, any>): Record<string, any> {
  const cleaned: Record<string, any> = { ...backend };
  for (const forbidden of FORBIDDEN_BACKEND_FIELDS) {
    delete cleaned[forbidden];
  }
  return cleaned;
}
