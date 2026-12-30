// Type definitions for Solar API

export type InstanceStatus = 'stopped' | 'starting' | 'running' | 'failed' | 'stopping';

export type HostStatus = 'online' | 'offline' | 'error';

/**
 * Drain lifecycle of a host (S-043). Independent of HostStatus: a draining
 * host is still online and still serving. Null/absent means normal operation.
 */
export type DrainState = 'draining' | 'drained';

export type BackendType =
  | 'llamacpp'
  | 'huggingface_causal'
  | 'huggingface_classification'
  | 'huggingface_embedding'
  | 'huggingface_vision'
  | 'huggingface_audio'
  | 'huggingface_decision'
  | 'whispercpp'
  | 'nemospeech'
  | 'sglang'
  | 'vllm';

/**
 * Speculative decoding implementations solar supports (llama-server --spec-type).
 * `draft-mtp` reuses the served model's own MTP heads; `draft-dspark` needs a
 * separate DSpark draft GGUF.
 */
export type SpecType = 'draft-mtp' | 'draft-dspark';

/**
 * How llama-server splits a model across multiple GPUs (--split-mode).
 * `none` keeps it on `main_gpu`, `layer` (llama.cpp's default) pipelines
 * layers, `row` splits weights by row, `tensor` is experimental.
 */
export type LlamaCppSplitMode = 'none' | 'layer' | 'row' | 'tensor';

export interface MemoryInfo {
  used_gb: number;
  total_gb: number;
  available_gb?: number;
  percent: number;
  memory_type: string;
}

// Base config interface with common fields
// Note: api_key is NOT part of instance config - instances always use host API key
export interface BaseInstanceConfig {
  backend_type: BackendType;
  alias: string;
  host: string;
  port?: number;
  /** HuggingFace download filters (allow_patterns) used when pulling the model */
  file_filters?: string[] | null;
  // Ownership marker (spec deployment-intent.md §5.1): set to "intent" + intent_id
  // for reconciler-managed instances; absent for manual instances.
  managed_by?: string | null;
  intent_id?: string | null;
}

// llama.cpp specific config
export interface LlamaCppConfig extends BaseInstanceConfig {
  backend_type: 'llamacpp';
  model: string;
  /** Filename, relative path or glob selecting the GGUF inside the pulled model directory */
  model_file?: string | null;
  /** Path to multimodal projector GGUF (llama-server --mmproj) */
  mmproj?: string;
  /** Whether to GPU-offload the multimodal projector (default: true) */
  mmproj_offload?: boolean;
  threads: number;
  n_gpu_layers: number;
  /** Comma-separated devices to offload to (llama-server --device), e.g. 'CUDA0,CUDA1' */
  devices?: string;
  /** How to split the model across GPUs (llama-server --split-mode) */
  split_mode?: LlamaCppSplitMode;
  /** Comma-separated per-GPU proportions (llama-server --tensor-split), e.g. '3,1' */
  tensor_split?: string;
  /** GPU for the model (split_mode none) or for KV and intermediate results (split_mode row) */
  main_gpu?: number;
  temp: number;
  top_p: number;
  top_k: number;
  min_p: number;
  ctx_size: number;
  chat_template_file?: string;
  chat_template_kwargs?: string;
  reasoning?: 'on' | 'off' | 'auto';
  reasoning_budget?: number;
  spec_type?: SpecType;
  /** Draft GGUF for draft-dspark (llama-server --spec-draft-model); filename or glob allowed */
  spec_draft_model?: string;
  spec_draft_n_max?: number;
  /** Minimum predicted acceptance before a drafted block is truncated (draft-dspark only) */
  spec_draft_conf_min?: number;
  cache_type_k?: string;
  cache_type_v?: string;
  rope_scaling?: string;
  rope_scale?: number;
  yarn_orig_ctx?: number;
  special?: boolean;
  ot?: string;
  model_type?: 'llm' | 'embedding' | 'reranker' | 'decision';
  pooling?: 'none' | 'mean' | 'cls' | 'last' | 'rank';
}

// HuggingFace Causal LM config
export interface HuggingFaceCausalConfig extends BaseInstanceConfig {
  backend_type: 'huggingface_causal';
  model_id: string;
  device: string;
  dtype: string;
  max_length: number;
  trust_remote_code?: boolean;
  use_flash_attention?: boolean;
}

// HuggingFace Classification config
export interface HuggingFaceClassificationConfig extends BaseInstanceConfig {
  backend_type: 'huggingface_classification';
  model_id: string;
  device: string;
  dtype: string;
  max_length: number;
  labels?: string[];
  trust_remote_code?: boolean;
}

// HuggingFace Embedding config
export interface HuggingFaceEmbeddingConfig extends BaseInstanceConfig {
  backend_type: 'huggingface_embedding';
  model_id: string;
  device: string;
  dtype: string;
  max_length: number;
  normalize_embeddings?: boolean;
  trust_remote_code?: boolean;
}

/**
 * whisper.cpp config. A single-purpose GGML runtime: it serves one model with
 * the transcription endpoint and nothing else, so there is no mode dropdown.
 * `model` is the resolved path to the GGUF; an intent sets `model_source` plus
 * `model_file` (a filename or glob inside the pulled snapshot).
 */
export interface WhisperCppConfig extends BaseInstanceConfig {
  backend_type: 'whispercpp';
  /** Local path to the whisper.cpp GGUF (whisper-server -m) */
  model: string;
  /** Pull source; resolved into `model` server-side */
  model_source?: string;
  /** Filename or glob inside the pulled snapshot */
  model_file?: string;
  alias: string;
  /** Spoken language, or 'auto' to detect */
  language?: string;
  threads?: number;
  device?: 'auto' | 'cpu';
}

/**
 * NeMo-Speech.cpp config. The Nemotron GGUF is paired with an encoder
 * sidecar and an optional speaker diarizer; `diarize` needs `diar_model`.
 */
export interface NemoSpeechConfig extends BaseInstanceConfig {
  backend_type: 'nemospeech';
  /** Local path to the decoder GGUF (nemo-speech serve --asr-model) */
  model: string;
  model_source?: string;
  model_file?: string;
  /** Encoder GGUF sidecar, when the release ships one */
  encoder?: string;
  /** Optional style instruction passed as --instruction */
  instruction?: string;
  /** Optional translation target passed as --translate-to */
  translate_to?: string;
  /** Speaker diarizer GGUF; required when `diarize` is on */
  diar_model?: string;
  alias: string;
  language?: string;
  diarize?: boolean;
  device?: 'auto' | 'cpu' | 'cuda';
}

/**
 * HuggingFace audio config: `pipeline("automatic-speech-recognition")` with
 * chunked long-form. `chunk_length_s` is the only way to transcribe audio
 * longer than a single window, and `batch_size` bounds the batch per chunk.
 */
export interface HuggingFaceAudioConfig extends BaseInstanceConfig {
  backend_type: 'huggingface_audio';
  model_id: string;
  model_source?: string;
  file_filters?: string[];
  device: string;
  dtype: string;
  language?: string;
  chunk_length_s: number;
  batch_size: number;
  trust_remote_code?: boolean;
}

/**
 * HuggingFace decision config: Transformers' DecisionPipeline behind
 * POST /v1/systemone. The model repo carries its own decision.json and
 * decision_template.jinja; `decision_config` overrides the config path.
 */
export interface HuggingFaceDecisionConfig extends BaseInstanceConfig {
  backend_type: 'huggingface_decision';
  model_id: string;
  model_source?: string;
  file_filters?: string[];
  device: string;
  dtype: string;
  trust_remote_code?: boolean;
  decision_config?: string;
}

/**
 * SGLang config. Typed fields cover the knobs that are stable across SGLang
 * releases; `extra_args` / `extra_env` carry everything else, since SGLang's
 * flag surface moves faster than this type can.
 *
 * The host owns `--port`, `--api-key` and `--served-model-name`, and resolves
 * `model_path` from `model_source` for intents.
 */
export interface SglangConfig extends BaseInstanceConfig {
  backend_type: 'sglang';
  /** Local path to the served model directory (sglang --model-path) */
  model_path: string;
  model_source?: string | null;
  // Parallelism and memory
  tp_size?: number;
  dp_size?: number;
  context_length?: number;
  mem_fraction_static?: number;
  chunked_prefill_size?: number;
  max_running_requests?: number;
  cuda_graph_max_bs?: number;
  cuda_graph_max_bs_decode?: number;
  swa_full_tokens_ratio?: number;
  // Model and kernels
  dtype?: string;
  quantization?: string;
  kv_cache_dtype?: string;
  moe_runner_backend?: string;
  speculative_algorithm?: string;
  trust_remote_code?: boolean;
  // Hierarchical (prompt) cache
  enable_hierarchical_cache?: boolean;
  hicache_ratio?: number;
  hicache_mem_layout?: string;
  hicache_io_backend?: string;
  hicache_storage_backend?: string;
  /** JSON object string, e.g. '{"max_size":"256G","eviction_ratio":0.9}' */
  hicache_storage_backend_extra_config?: string;
  hicache_storage_prefetch_policy?: string;
  // Escape hatches
  extra_args?: string[];
  extra_env?: Record<string, string>;
}

/**
 * vLLM config. Typed fields cover the knobs that are stable across vLLM
 * releases; `extra_args` / `extra_env` carry everything else.
 *
 * The host owns `--host`, `--port`, `--api-key`, `--model`,
 * `--served-model-name`, `--enable-prompt-tokens-details` and
 * `--disable-log-stats`, and resolves `model_path` from `model_source` for
 * intents. Unlike SGLang, vLLM performs no `:` parsing on model names, so the
 * alias is served verbatim.
 */
export interface VllmConfig extends BaseInstanceConfig {
  backend_type: 'vllm';
  /** Local path to the served model directory (the positional `vllm serve` model argument) */
  model_path: string;
  model_source?: string | null;
  // Parallelism and memory
  tensor_parallel_size?: number;
  pipeline_parallel_size?: number;
  max_model_len?: number;
  gpu_memory_utilization?: number;
  max_num_seqs?: number;
  max_num_batched_tokens?: number;
  // Model and kernels
  dtype?: string;
  quantization?: string;
  kv_cache_dtype?: string;
  moe_backend?: string;
  trust_remote_code?: boolean;
  enforce_eager?: boolean;
  /** Prefix cache on/off (`--enable-prefix-caching` / `--no-enable-prefix-caching`); undefined leaves the engine default */
  enable_prefix_caching?: boolean;
  /** JSON object string, e.g. '{"method":"mtp","num_speculative_tokens":5}' */
  speculative_config?: string;
  tool_call_parser?: string;
  reasoning_parser?: string;
  enable_auto_tool_choice?: boolean;
  // Escape hatches
  extra_args?: string[];
  extra_env?: Record<string, string>;
}

// Union type for all config types
export type InstanceConfig =
  | LlamaCppConfig
  | HuggingFaceCausalConfig
  | HuggingFaceClassificationConfig
  | HuggingFaceEmbeddingConfig
  | HuggingFaceAudioConfig
  | HuggingFaceDecisionConfig
  | WhisperCppConfig
  | NemoSpeechConfig
  | SglangConfig
  | VllmConfig;

// Helper to check backend type
export function isLlamaCppConfig(config: InstanceConfig): config is LlamaCppConfig {
  return config.backend_type === 'llamacpp' || !('backend_type' in config) || config.backend_type === undefined;
}

export function isHuggingFaceCausalConfig(config: InstanceConfig): config is HuggingFaceCausalConfig {
  return config.backend_type === 'huggingface_causal';
}

export function isHuggingFaceClassificationConfig(config: InstanceConfig): config is HuggingFaceClassificationConfig {
  return config.backend_type === 'huggingface_classification';
}

export function isHuggingFaceEmbeddingConfig(config: InstanceConfig): config is HuggingFaceEmbeddingConfig {
  return config.backend_type === 'huggingface_embedding';
}

export function isHuggingFaceAudioConfig(config: InstanceConfig): config is HuggingFaceAudioConfig {
  return config.backend_type === 'huggingface_audio';
}

export function isHuggingFaceDecisionConfig(config: InstanceConfig): config is HuggingFaceDecisionConfig {
  return config.backend_type === 'huggingface_decision';
}

export function isWhisperCppConfig(config: InstanceConfig): config is WhisperCppConfig {
  return config.backend_type === 'whispercpp';
}

export function isNemoSpeechConfig(config: InstanceConfig): config is NemoSpeechConfig {
  return config.backend_type === 'nemospeech';
}

/** True for the three audio backends, which share the transcription endpoint. */
export function isAudioConfig(config: InstanceConfig): boolean {
  return isWhisperCppConfig(config) || isNemoSpeechConfig(config) || isHuggingFaceAudioConfig(config);
}

export function isSglangConfig(config: InstanceConfig): config is SglangConfig {
  return config.backend_type === 'sglang';
}

export function isVllmConfig(config: InstanceConfig): config is VllmConfig {
  return config.backend_type === 'vllm';
}

export function getBackendType(config: InstanceConfig): BackendType {
  if ('backend_type' in config && config.backend_type) {
    return config.backend_type;
  }
  // Legacy configs without backend_type are llamacpp
  return 'llamacpp';
}

export function getBackendLabel(backendType: BackendType): string {
  switch (backendType) {
    case 'llamacpp':
      return 'llama.cpp';
    case 'huggingface_causal':
      return 'HF Causal';
    case 'huggingface_classification':
      return 'HF Classifier';
    case 'huggingface_embedding':
      return 'HF Embedding';
    case 'huggingface_audio':
      return 'HF Audio';
    case 'huggingface_decision':
      return 'HF Decision';
    case 'whispercpp':
      return 'whisper.cpp';
    case 'nemospeech':
      return 'NeMo-Speech.cpp';
    case 'sglang':
      return 'SGLang';
    case 'vllm':
      return 'vLLM';
    default:
      return backendType;
  }
}

export function getBackendColor(backendType: BackendType): string {
  switch (backendType) {
    case 'llamacpp':
      return 'bg-nord-10 text-nord-6'; // Blue
    case 'huggingface_causal':
      return 'bg-nord-14 text-nord-0'; // Green
    case 'huggingface_classification':
      return 'bg-nord-13 text-nord-0'; // Yellow
    case 'huggingface_embedding':
      return 'bg-nord-15 text-nord-6'; // Purple
    case 'huggingface_audio':
      return 'bg-nord-9 text-nord-6'; // Deep blue
    case 'huggingface_decision':
      return 'bg-nord-6 text-nord-0'; // Snow
    case 'whispercpp':
      return 'bg-nord-4 text-nord-0'; // Light blue
    case 'nemospeech':
      return 'bg-nord-11 text-nord-6'; // Red
    case 'sglang':
      return 'bg-nord-7 text-nord-0'; // Teal
    case 'vllm':
      return 'bg-nord-12 text-nord-0'; // Orange
    default:
      return 'bg-nord-3 text-nord-4';
  }
}

// Model category type for routing/display purposes
export type ModelCategory = 'generation' | 'embedding' | 'classification' | 'reranker' | 'transcription' | 'decision';

// Get the effective model category considering llama.cpp model_type
export function getModelCategory(config: InstanceConfig): ModelCategory {
  if (isLlamaCppConfig(config)) {
    const llamaConfig = config as LlamaCppConfig;
    switch (llamaConfig.model_type) {
      case 'embedding':
        return 'embedding';
      case 'reranker':
        return 'reranker';
      case 'decision':
        return 'decision';
      default:
        return 'generation';
    }
  }
  if (isHuggingFaceClassificationConfig(config)) {
    return 'classification';
  }
  if (isHuggingFaceEmbeddingConfig(config)) {
    return 'embedding';
  }
  if (isHuggingFaceDecisionConfig(config)) {
    return 'decision';
  }
  if (isAudioConfig(config)) {
    return 'transcription';
  }
  return 'generation';
}

// Get display label for the full model type (including llama.cpp mode)
export function getFullModelLabel(config: InstanceConfig): string {
  if (isLlamaCppConfig(config)) {
    const llamaConfig = config as LlamaCppConfig;
    switch (llamaConfig.model_type) {
      case 'embedding':
        return 'llama.cpp Embedding';
      case 'reranker':
        return 'llama.cpp Reranker';
      case 'decision':
        return 'llama.cpp Decision';
      default:
        return 'llama.cpp';
    }
  }
  return getBackendLabel(getBackendType(config));
}

// Get color class for the full model type (including llama.cpp mode)
export function getFullModelColor(config: InstanceConfig): string {
  if (isLlamaCppConfig(config)) {
    const llamaConfig = config as LlamaCppConfig;
    switch (llamaConfig.model_type) {
      case 'embedding':
        return 'bg-nord-15 text-nord-6'; // Purple (same as HF Embedding)
      case 'reranker':
        return 'bg-nord-12 text-nord-6'; // Orange for reranker
      case 'decision':
        return 'bg-nord-6 text-nord-0'; // Snow for decision
      default:
        return 'bg-nord-10 text-nord-6'; // Blue
    }
  }
  return getBackendColor(getBackendType(config));
}

// Get hex color for the full model type (for ReactFlow nodes)
export function getFullModelHexColor(config: InstanceConfig): string {
  if (isLlamaCppConfig(config)) {
    const llamaConfig = config as LlamaCppConfig;
    switch (llamaConfig.model_type) {
      case 'embedding':
        return '#B48EAD'; // Purple
      case 'reranker':
        return '#D08770'; // Orange
      case 'decision':
        return '#ECEFF4'; // Snow
      default:
        return '#5E81AC'; // Blue
    }
  }
  switch (getBackendType(config)) {
    case 'huggingface_causal':
      return '#A3BE8C'; // Green
    case 'huggingface_classification':
      return '#EBCB8B'; // Yellow
    case 'huggingface_embedding':
      return '#B48EAD'; // Purple
    case 'huggingface_audio':
      return '#81A1C1'; // Deep blue
    case 'huggingface_decision':
      return '#ECEFF4'; // Snow
    case 'whispercpp':
      return '#88C0D0'; // Light blue
    case 'nemospeech':
      return '#BF616A'; // Red
    case 'sglang':
      return '#8FBCBB'; // Teal
    case 'vllm':
      return '#D08770'; // Orange
    default:
      return '#4C566A';
  }
}

export interface Instance {
  id: string;
  config: InstanceConfig;
  status: InstanceStatus;
  port?: number;
  pid?: number;
  created_at: string;
  started_at?: string;
  error_message?: string;
  retry_count: number;
  supported_endpoints?: string[];
  // Ephemeral runtime fields (provided via separate state API/WS)
  busy?: boolean;
  prefill_progress?: number;
  active_slots?: number;
  // Ownership marker may also surface at the top level (payload position
  // depends on solar-control version — check both locations defensively).
  managed_by?: string | null;
  intent_id?: string | null;
  /** S-058: physical devices this instance runs on. */
  gpu_ids?: number[] | null;
}

export interface Host {
  id: string;
  name: string;
  url: string;
  api_key: string;
  status: HostStatus;
  last_seen?: string;
  memory?: MemoryInfo;
  gpu_type?: string;
  roles?: string[];
  /** Backend types the host reports it can run; empty/absent means unknown */
  supported_backends?: string[];
  disk_total_gb?: number;
  disk_used_gb?: number;
  disk_available_gb?: number;
  memory_available_gb?: number;
  version?: string;
  drain_state?: DrainState | null;
  drain_requested_at?: string | null;
  created_at: string;
}

export interface HostWithInstances extends Host {
  instances?: Instance[];
}

export interface LogMessage {
  seq: number;
  timestamp: string;
  line: string;
}

export interface ModelInfo {
  id: string;
  object: string;
  created: number;
  owned_by: string;
}

// Runtime state structures
export interface InstanceRuntimeState {
  instance_id: string;
  busy: boolean;
  phase: 'idle' | 'prefill' | 'generating';
  prefill_progress?: number | null;
  active_slots: number;
  slot_id?: number | null;
  task_id?: number | null;
  prefill_prompt_tokens?: number | null;
  generated_tokens?: number | null;
  decode_tps?: number | null;
  decode_ms_per_token?: number | null;
  checkpoint_index?: number | null;
  checkpoint_total?: number | null;
  timestamp: string;
}

/** Atomic per-instance runtime state carried by an instance_state snapshot
 *  entry. Shared by the REST snapshot (GET /api/routing/state) and the WS
 *  routing_snapshot event, so its shape is defined once. */
export interface InstanceStateData {
  busy: boolean;
  phase?: string | null;
  prefill_progress?: number | null;
  active_slots: number;
  slot_id?: number | null;
  task_id?: number | null;
  prefill_prompt_tokens?: number | null;
  generated_tokens?: number | null;
  decode_tps?: number | null;
  decode_ms_per_token?: number | null;
  checkpoint_index?: number | null;
  checkpoint_total?: number | null;
  /** The state's own report time, as the server measured it. Ageing is done
   *  from this when present, so the client and the snapshot agree on the cut. */
  reported_at?: string;
  /** Client-side receipt stamp (Date.now()); the fallback when the payload has
   *  no timestamp. States the fleet stopped reporting are not current. */
  received_at?: number;
}

export interface InstanceStateEvent {
  seq: number;
  timestamp: string;
  type: 'instance_state';
  data: InstanceRuntimeState;
}

export interface HostCreateRequest {
  name: string;
  url: string;
  api_key: string;
}

export interface PendingHost {
  pending_id: string;
  api_key_preview: string;
  host_name: string;
  instance_count?: number;
  connected_at: string;
}

export interface PendingHostApproveRequest {
  name: string;
  url: string;
}

export interface InstanceCreateRequest {
  config: InstanceConfig;
}

// Gateway monitoring
export interface GatewayStats {
  from: string;
  to: string;
  completed: number;
  missed: number;
  error: number;
  rerouted_requests: number;
  token_in_total: number;
  /** Prompt-cache hit portion of token_in_total (cache-aware backends only). */
  token_cached_total: number;
  /** token_in_total - token_cached_total: the input actually evaluated. */
  token_uncached_total: number;
  /** Sum of prompt_tokens over cache-aware success rows; the rate's
   *  denominator. Exposed so the live merge can add to a real baseline. */
  token_in_measured_total: number;
  /** cached / measured input; the denominator only counts cache-aware rows. */
  cache_hit_rate: number;
  token_out_total: number;
  avg_tokens_in: number;
  avg_tokens_out: number;
  models?: Array<{
    model: string;
    completed: number;
    token_in: number;
    token_cached: number;
    token_out: number;
    avg_duration_s: number;
  }>;
  hosts?: Array<{
    host_id: string;
    host_name?: string;
    completed: number;
    token_in: number;
    token_cached: number;
    token_out: number;
    avg_duration_s: number;
  }>;
  users?: Array<{
    api_key_id: string;
    api_key_name: string;
    /** Name of the endpoint the key belongs to (keys are endpoint-scoped). */
    endpoint_name?: string | null;
    completed: number;
    token_in: number;
    /** Sum of prompt_tokens over the key's cache-aware success rows; the By
     *  User hit ratio's denominator. 0 means no cache-aware row, so the ratio
     *  is unknown (a dash), not 0%. */
    token_in_measured: number;
    token_cached: number;
    token_out: number;
    avg_duration_s: number;
  }>;
}

/** One bucket of the gateway time series. Empty buckets are zero-filled by
 *  the API, so a flat stretch means no traffic rather than a missing sample. */
export interface GatewayTimeseriesPoint {
  ts: string;
  success: number;
  error: number;
  missed: number;
  token_in: number;
  /** Prompt-cache hit portion of token_in in this bucket (0 when unknown). */
  token_cached: number;
  token_out: number;
  /** Null when the bucket had no successful request to measure. */
  avg_duration_s: number | null;
}

export type GatewayBucket = '1m' | '5m' | '15m' | '1h' | '6h' | '1d' | '7d';

export type GatewayGroupBy = 'none' | 'endpoint' | 'model' | 'host';

/** One breakdown series. `key` is an endpoint id, model name or host id
 *  depending on `group_by`; every series shares the combined bucket grid. */
export interface GatewayTimeseriesSeries {
  key: string;
  total: number;
  points: GatewayTimeseriesPoint[];
}

export interface GatewayTimeseries {
  from: string;
  to: string;
  /** The bucket the server actually used — 'auto' resolves to one of these. */
  bucket: GatewayBucket;
  group_by: GatewayGroupBy;
  points: GatewayTimeseriesPoint[];
  series: GatewayTimeseriesSeries[];
  /** True when the long tail of groups was dropped to keep the chart readable. */
  series_truncated: boolean;
}

export interface GatewayRequestSummary {
  request_id: string;
  request_type?: string; // chat, completion, embedding, classification, etc.
  status: 'success' | 'error' | 'missed';
  model?: string;
  resolved_model?: string;
  endpoint?: string;
  endpoint_id?: string;
  /** Named /v1 credential that authenticated the request (NULL = management key or pre-attribution row). */
  api_key_id?: string;
  api_key_name?: string;
  client_ip?: string;
  stream?: boolean;
  attempts: number;
  start_timestamp?: string;
  end_timestamp: string;
  duration_s?: number;
  host_id?: string;
  host_name?: string;
  instance_id?: string;
  instance_url?: string;
  error_message?: string;
  prompt_tokens?: number;
  /** Prompt-cache hit portion of prompt_tokens; null/absent = not cache-aware. */
  cached_tokens?: number | null;
  completion_tokens?: number;
  total_tokens?: number;
  decode_tps?: number;
  decode_ms_per_token?: number;
}

export interface GatewayRequestsResponse {
  from: string;
  to: string;
  page: number;
  limit: number;
  total: number;
  items: GatewayRequestSummary[];
}

export interface GatewayEventDTO {
  type: 'request_error' | 'request_reroute';
  data?: any;
  timestamp?: string;
}

// API Endpoint management (multi-tenant API keys)
/** C4: terminal + live pull progress cached by control (GET /api/pulls). */
export interface PullProgressEntry {
  at: string;
  data: {
    source_uri: string;
    phase: string;
    bytes_done?: number | null;
    bytes_total?: number | null;
    speed_bps?: number | null;
    error?: string | null;
  };
}

/** One in-flight request in the authoritative routing snapshot. */
export interface RoutingStateActiveRequest {
  request_id: string;
  model?: string | null;
  resolved_model?: string | null;
  endpoint?: string | null;
  /** Endpoint record the request arrived on (the graph's endpoint node id). */
  endpoint_id?: string | null;
  host_id?: string | null;
  host_name?: string | null;
  instance_id?: string | null;
  attempt?: number | null;
  timestamp?: string | null;
  /** API key that started the request; null/absent for management traffic. */
  api_key_id?: string | null;
  api_key_name?: string | null;
  /** 'queued' when not yet routed, else 'processing'. */
  status: 'queued' | 'processing';
}

/** Concurrent in-flight requests for one API key on one model. */
export interface ModelUserCount {
  api_key_id: string | null;
  api_key_name: string | null;
  count: number;
}

/** One host:instance runtime state entry in the routing snapshot. */
export interface RoutingStateInstance {
  host_id: string;
  instance_id: string;
  timestamp?: string | null;
  data: InstanceStateData;
}

/** Server-computed routing aggregates (replaces client-side re-derivation). */
export interface RoutingStateAggregates {
  by_instance: Record<string, number>;
  by_host: Record<string, number>;
  by_model: Record<string, number>;
  /** endpoint record id -> in-flight count */
  by_endpoint: Record<string, number>;
  /** model -> per-API-key in-flight counts, biggest first. Additive field. */
  by_model_user?: Record<string, ModelUserCount[]>;
  queued: number;
  processing: number;
  /** @deprecated /routing no longer reads this; /gateway owns the error surface. */
  errored: number;
}

/**
 * How long an instance state stays current after its reported timestamp.
 * Fallback used until the first snapshot advertises the server's value, so a
 * client never invents its own freshness rule.
 */
export const DEFAULT_INSTANCE_STATE_STALE_MS = 60_000;

/**
 * The authoritative fleet routing snapshot mirrored by GET /api/routing/state.
 * Byte-for-byte the same shape as the WS `routing_snapshot` event, so a
 * disconnected client can fall back to it without remapping.
 */
export interface RoutingState {
  schema_version: number;
  generated_at: string;
  /** Server-owned freshness window for instance states (seconds). */
  instance_state_stale_after_s?: number;
  hosts?: Array<Record<string, unknown>>;
  instance_states: RoutingStateInstance[];
  active_requests: RoutingStateActiveRequest[];
  aggregates?: RoutingStateAggregates;
  /**
   * ApiEndpoint records (same shape as the `endpoints_update` payload). Null
   * means the endpoint table could not be read, so a client keeps the list it
   * already has instead of clearing the endpoint column.
   */
  endpoints: ApiEndpoint[] | null;
  pending_hosts?: Array<Record<string, unknown>>;
}

export interface ApiEndpoint {
  id: string;
  name: string;
  description?: string | null;
  /** When true every registry alias is served; model_patterns is ignored. */
  serve_all_models: boolean;
  /** Glob patterns over registry aliases (fnmatch), e.g. `iris-osl:*`. */
  model_patterns: string[];
  /** Number of API keys currently attached to the endpoint. */
  key_count: number;
  created_at: string;
  updated_at: string;
}

export interface EndpointCreateRequest {
  name: string;
  description?: string | null;
  serve_all_models?: boolean;
  model_patterns?: string[];
}

export interface EndpointUpdateRequest {
  name?: string;
  description?: string | null;
  serve_all_models?: boolean;
  model_patterns?: string[];
}

export interface ApiKey {
  id: string;
  endpoint_id: string;
  name: string;
  /** The credential. Sent in full by create/rotate; mask it in lists. */
  key: string;
  description?: string | null;
  enabled: boolean;
  last_used_at?: string | null;
  concurrency_group_id: string | null;
  concurrency_overrides: Record<string, number | null>;
  created_at: string;
  updated_at: string;
}

export interface ApiKeyCreateRequest {
  endpoint_id: string;
  name: string;
  description?: string | null;
  concurrency_group_id?: string | null;
  concurrency_overrides?: Record<string, number | null>;
}

export interface ApiKeyUpdateRequest {
  name?: string;
  description?: string | null;
  enabled?: boolean;
  endpoint_id?: string;
  concurrency_group_id?: string | null;
  concurrency_overrides?: Record<string, number | null>;
}

// Concurrency limits

export interface ConcurrencyGroup {
  id: string;
  name: string;
  limits: Record<string, number>;
  created_at: string;
  updated_at: string;
}

export interface ConcurrencyGroupCreateRequest {
  name: string;
  limits?: Record<string, number>;
}

export interface ConcurrencyGroupUpdateRequest {
  name?: string;
  limits?: Record<string, number>;
}

export interface ConcurrencyIdeal {
  alias: string;
  ideal: number;
  created_at: string;
  updated_at: string;
}

export interface ConcurrencyLoadEntry {
  alias: string;
  active: number;
  ideal: number | null;
}

export interface ConcurrencyLoadResponse {
  generated_at: string;
  models: ConcurrencyLoadEntry[];
}

export interface ModelPreviewRequest {
  serve_all_models: boolean;
  model_patterns: string[];
}

export interface ModelPreviewResponse {
  /** Registry aliases matched by the previewed scope. */
  aliases: string[];
  count: number;
  /** Every registry alias with a live instance, for the pick list. */
  available?: string[];
}

export interface EndpointModelsResponse {
  endpoint: ApiEndpoint;
  aliases: string[];
  count: number;
}

export interface EndpointUsageStats {
  total_requests: number;
  successful_requests: number;
  error_requests: number;
  missed_requests: number;
  total_prompt_tokens: number;
  total_completion_tokens: number;
  total_cached_tokens: number;
  total_tokens: number;
  avg_duration_s: number | null;
  avg_decode_tps: number | null;
}

export interface EndpointUsageResponse {
  endpoint: ApiEndpoint;
  hours: number;
  usage: EndpointUsageStats;
}

// Model catalog (D-018: GET /api/catalog/models)
export type CatalogEnrichmentStatus = 'ok' | 'partial' | 'unavailable';
export type CatalogSolarStatus = 'available' | 'deployed' | 'unavailable' | 'unknown';

export interface CatalogDeployedHost {
  host_id: string;
  host_name: string;
  size_bytes: number;
  path: string;
}

export interface CatalogRunningInstance {
  host_id: string;
  host_name: string;
  instance_id: string;
}

export interface CatalogSolarRuntime {
  status: CatalogSolarStatus;
  running_instances: number;
  deployed_hosts: CatalogDeployedHost[];
  instances: CatalogRunningInstance[];
}

export interface CatalogModelItem {
  name: string;
  category: string;
  description: string | null;
  versions_count: number;
  latest_version: string | null;
  created_at: string;
  solar: CatalogSolarRuntime;
}

export interface CatalogResponse {
  total: number;
  items: CatalogModelItem[];
  meta: { enrichment: CatalogEnrichmentStatus };
}

// ─── Catalog version listing and deletion (S-048 / U-008) ───

export interface CatalogModelVersion {
  version: string;
  harbor_ref: string;
  created_at: string;
  size_bytes: number | null;
  checksum: string | null;
  /** Per-version Solar runtime context — what blocks a version delete. */
  solar: {
    running_instances: number;
    deployed_hosts: CatalogDeployedHost[];
  };
}

export interface CatalogVersionsResponse {
  versions: CatalogModelVersion[];
}

export interface CatalogDeleteFailure {
  version: string;
  detail: string;
}

export interface CatalogDeleteResult {
  name: string;
  deleted: string[];
  failed: CatalogDeleteFailure[];
  artifact_removed: boolean;
  harbor_repository_removed: boolean;
}

// ─── Declarative deployment intents (U-003, spec deployment-intent.md §4/§10) ───

export type IntentPhase = 'pending' | 'reconciling' | 'ready' | 'degraded' | 'failed' | 'deleting' | 'deleted';
export type ReconcileState = 'idle' | 'in_progress' | 'succeeded' | 'failed';
export type IntentPriority = 'production' | 'staging' | 'ephemeral';
export type IntentStrategy = 'rolling' | 'immediate';

export interface IntentPlacement {
  roles: string[];
  gpu_type?: string | null;
  host_allow: string[];
  host_deny: string[];
}

export interface IntentResources {
  vram_gb?: number | null;
  ram_gb?: number | null;
  /** S-058: how many physical devices the intent needs; derived from the
   * backend when unset. Physical device ids are never user-settable. */
  gpu_count?: number | null;
}

export interface IntentCreateRequest {
  alias: string;
  model_source: string;
  replicas?: number;
  priority?: IntentPriority;
  strategy?: IntentStrategy;
  backend: Record<string, any>;
  placement?: Partial<IntentPlacement>;
  resources?: Partial<IntentResources>;
  metadata?: Record<string, string>;
}

/**
 * PUT /api/intents/{id} body (S-044). Same shape as create with
 * full-replace semantics: anything omitted is reset to its default, so the
 * form always sends a complete spec. `alias` must equal the stored alias.
 */
export type IntentUpdateRequest = IntentCreateRequest;

export interface ReplicaEntry {
  host_id?: string | null;
  host_name?: string | null;
  instance_id?: string | null;
  state?: string | null;
  model_source?: string | null;
  healthy: boolean;
  message?: string | null;
  updated_at?: string | null;
}

export interface IntentCondition {
  type: string;
  status: boolean;
  reason: string;
  message: string;
  last_transition: string;
}

export interface StrategyProgress {
  strategy: string;
  target_model_source?: string | null;
  /** Replicas this rollout is replacing, as identified by the reconciler. */
  drifted_instance_ids?: string[] | null;
  phase?: string | null;
  step?: string | null;
  updated: number;
  in_progress: number;
  failed: number;
  current_host_id?: string | null;
  current_instance_id?: string | null;
  pending_hosts?: string[];
  failed_hosts?: string[];
  started_at?: string | null;
  message?: string | null;
}

export interface IntentLastError {
  code: string;
  message: string;
  host_id?: string | null;
  source_uri?: string | null;
  at: string;
  /** C2: the instance that failed — links the error to its process logs. */
  instance_id?: string | null;
  /** C2: tail of the process log the host attached to the failure. */
  log_tail?: string[] | null;
  /** C4: true when the action gave up while the host was still working (e.g. still downloading). */
  recoverable?: boolean;
}

export interface IntentStatus {
  phase: IntentPhase;
  reconcile: ReconcileState;
  desired_replicas: number;
  observed_replicas: number;
  ready_replicas: number;
  updated_replicas: number;
  available: boolean;
  shortfall: number;
  replica_set: ReplicaEntry[];
  conditions: IntentCondition[];
  strategy_progress: StrategyProgress | null;
  last_error: IntentLastError | null;
  /** Set while an edited spec is still rolling out (S-044). */
  spec_changed_at?: string | null;
  /** C1: consecutive drift-driven REPLACE rounds for a pending spec change. */
  drift_replace_attempts?: number;
  /** C3: why the intent cannot be fully placed (Degraded condition detail). */
  shortfall_reason?: string | null;
  created_at?: string | null;
  updated_at?: string | null;
  last_reconciled_at?: string | null;
  ready_at?: string | null;
}

/** A per-field message from intent validation — an error or an advisory. */
export interface IntentFieldNotice {
  field: string;
  message: string;
}

export interface Intent {
  id: string;
  alias: string;
  model_source: string;
  replicas: number;
  priority: string;
  strategy: string;
  backend: Record<string, any>;
  placement: IntentPlacement;
  resources: IntentResources;
  metadata: Record<string, string>;
  status: IntentStatus;
  /** C3: advisory warnings from create/update — response-only, never persisted. */
  warnings?: IntentFieldNotice[] | null;
}

export interface IntentDeletedResponse {
  id: string;
  alias: string;
  phase: IntentPhase;
  message: string;
}

// ─── Virtual models (S-060) ─────────────────────────────────────────

export interface VirtualModelContract {
  /** Minimum context window (tokens) every target must report. Unset = no constraint. */
  context_size?: number | null;
  /** Capability strings (e.g. "multimodal") every target must advertise. Unset = no constraint. */
  capabilities?: string[] | null;
}

/** Live per-target status from GET /api/virtual-models. */
export type TargetStatus = 'satisfied' | 'missing' | 'unverified' | `violating: ${string}`;

export interface VirtualModel {
  id: string;
  name: string;
  targets: string[];
  description?: string | null;
  contract: VirtualModelContract;
  created_at?: string | null;
  updated_at?: string | null;
  /** Save-time advisory warnings (create/update responses only). */
  warnings?: string[];
  /** target alias -> "satisfied" | "missing" | "violating: <reason>" (list responses only). */
  target_status?: Record<string, string> | null;
}

export interface VirtualModelCreateRequest {
  name: string;
  targets: string[];
  description?: string | null;
  contract?: VirtualModelContract;
}

export interface VirtualModelUpdateRequest {
  targets?: string[];
  description?: string | null;
  contract?: VirtualModelContract;
}

// ─── Resource utilization (U-004, GET /api/resources — S-035 + PR #62) ───

export interface ActiveJobSummary {
  job_id: string;
  submission_id?: string | null;
  name?: string | null;
  status: string;
  current_step_name?: string | null;
  current_step_index?: number | null;
  last_step_name?: string | null;
  last_step_index?: number | null;
  pipeline?: string[];
  resource_hints?: Record<string, unknown>;
  started_at?: string | null;
  completed_at?: string | null;
  error_message?: string | null;
}

export interface HostInstanceSummary {
  id: string;
  alias?: string | null;
  status?: string | null;
  backend_type?: string | null;
  port?: number | null;
  supported_endpoints?: string[];
  /** 'intent' for reconciler-managed replicas, absent for manual instances (S-043) */
  managed_by?: string | null;
  intent_id?: string | null;
  /** S-058: physical devices the instance runs on (from the WS payload). */
  gpu_ids?: number[] | null;
}

export interface GpuInfo {
  index: number;
  name: string;
  total_gb: number;
  used_gb: number;
  available_gb: number;
}

export interface HostReservationSummary {
  id: string;
  job_id: string; // owner — attribution for the reserved segment
  workload_type: string;
  status: string; // 'pending' | 'running'
  vram_gb?: number;
  ram_gb?: number;
  disk_gb?: number | null;
  /** S-058: resolved device set (host-side decision for training reservations). */
  gpu_ids?: number[] | null;
  gpu_count?: number;
  actual_vram_gb?: number | null; // set only for running reservations
  actual_ram_gb?: number | null;
  actual_disk_gb?: number | null;
  expires_at?: string | null;
}

export interface HostResourceSnapshot {
  host_id: string;
  host_name: string;
  url: string;
  status: HostStatus;
  drain_state?: DrainState | null;
  roles: string[];
  gpu_type?: string | null;
  version?: string | null;
  reachable: boolean;
  error?: string | null;
  vram_total_gb?: number | null;
  vram_system_used_gb?: number | null;
  vram_reserved_headroom_gb?: number | null;
  vram_reported_used_gb?: number | null;
  vram_available_gb?: number | null;
  ram_total_gb?: number | null;
  ram_system_used_gb?: number | null;
  ram_reserved_headroom_gb?: number | null;
  ram_reported_used_gb?: number | null;
  ram_available_gb?: number | null;
  disk_total_gb?: number | null;
  disk_system_used_gb?: number | null;
  disk_reserved_headroom_gb?: number | null;
  disk_reported_used_gb?: number | null;
  disk_available_gb?: number | null;
  instance_count: number;
  running_instance_count: number;
  /** S-058: per-device GPU telemetry; empty on Mac/CPU hosts and on hosts
   * without the new agent (D6 aggregate fallback). */
  gpus?: GpuInfo[];
  instances: HostInstanceSummary[]; // PR #62 — aliases included
  active_jobs: ActiveJobSummary[];
  reservation_count: number;
  reservation_vram_total_gb: number;
  reservation_ram_total_gb: number;
  reservation_disk_total_gb: number;
  reservations: HostReservationSummary[]; // PR #62 — per-reservation details
  vram_training_used_gb: number; // PR #62 — Σ actuals of running reservations
  ram_training_used_gb: number;
  disk_training_used_gb: number;
  snapshot_timestamp?: string | null;
}

export interface AggregatedResourceResponse {
  hosts: HostResourceSnapshot[];
  total_hosts: number;
  reachable_hosts: number;
  unreachable_hosts: number;
}

export interface ResourcesQueryParams {
  role?: string;
  gpu_type?: string;
  min_available_vram_gb?: number;
  min_available_ram_gb?: number;
}

// ─── Host draining (U-005, S-043 §5) ───

/** Something that prevents a drain from starting. */
export interface DrainBlocker {
  kind: 'manual_instance' | 'active_job' | string;
  id: string;
  name?: string | null;
  detail: string;
}

/** An intent-managed replica still on a draining host. */
export interface DrainReplica {
  instance_id: string;
  alias?: string | null;
  intent_id?: string | null;
  status?: string | null;
  /** Why this replica cannot be moved right now; null while it is movable. */
  blocked_reason?: string | null;
}

export interface HostDrainStatus {
  host_id: string;
  host_name: string;
  drain_state?: DrainState | null;
  drain_requested_at?: string | null;
  /** Draining, but every remaining replica is blocked — needs an operator. */
  stalled: boolean;
  managed_remaining: number;
  manual_running: number;
  replicas: DrainReplica[];
  blockers: DrainBlocker[];
}

// ─── Host storage management (GET /api/storage/hosts etc.) ───

export type StoredModelOrigin = 'repository' | 'huggingface' | 'local' | 'unknown';

/** An instance currently using a stored model. */
export interface StoredInstanceRef {
  instance_id: string;
  alias: string;
  status: string;
  /** S-058: physical devices the instance runs on. */
  gpu_ids?: number[] | null;
}

/** One file inside a stored model directory (relative name + size). */
export interface StoredModelFile {
  name: string;
  size_bytes: number;
}

/** One model stored on one host (manifest entry + usage). */
export interface StoredModel {
  slug: string;
  model_name: string | null;
  version: string | null;
  category: string | null;
  source_uri: string | null;
  origin: StoredModelOrigin;
  harbor_ref: string | null;
  path: string;
  size_bytes: number;
  downloaded_at: string | null;
  in_use_by: StoredInstanceRef[];
  /** Per-file inventory — enables filter-aware (smart) deletion. */
  files: StoredModelFile[];
}

/** Storage inventory for one host. */
export interface HostStorage {
  host_id: string;
  host_name: string;
  reachable: boolean;
  error: string | null;
  disk_total_gb: number | null;
  disk_used_gb: number | null;
  disk_available_gb: number | null;
  total_size_bytes: number;
  models: StoredModel[];
}

/** Cluster-wide storage inventory. */
export interface StorageResponse {
  hosts: HostStorage[];
  unreachable_hosts: string[];
  generated_at: string;
}

export interface StorageDeleteItem {
  host_id: string;
  slug: string;
  /** Exact file names to delete within the model (smart delete). Omitted = whole model. */
  filters?: string[] | null;
}

export type StorageDeleteStatus = 'deleted' | 'in_use' | 'not_found' | 'unreachable' | 'error';

/** Per-item outcome of a bulk delete. */
export interface StorageDeleteResult {
  host_id: string;
  host_name: string;
  slug: string;
  status: StorageDeleteStatus;
  detail: string | null;
  freed_bytes: number;
}

// ─── Artifact upload (S-047 / U-007) ───

export type UploadCategory = 'model' | 'dataset';

export type UploadSessionState = 'pending' | 'uploading' | 'completing' | 'completed' | 'failed' | 'aborted';

export interface UploadFileDeclaration {
  path: string;
  size: number;
}

export interface CreateUploadRequest {
  category: UploadCategory;
  name: string;
  version?: string;
  files: UploadFileDeclaration[];
  metadata?: Record<string, any>;
}

export interface CreateUploadResponse {
  upload_id: string;
  harbor_ref: string;
  name: string;
  version: string;
  expires_at: string;
}

export interface UploadFileResult {
  path: string;
  digest: string;
  size: number;
}

export interface UploadFileStatus {
  path: string;
  size: number;
  digest: string | null;
  uploaded: boolean;
}

export interface UploadStatusResponse {
  upload_id: string;
  state: UploadSessionState;
  files: UploadFileStatus[];
  bytes_total: number;
  bytes_done: number;
}

export interface CompleteUploadResponse {
  name: string;
  version: string;
  category: UploadCategory;
  harbor_ref: string;
  size_bytes: number;
  registration: Record<string, any>;
}
