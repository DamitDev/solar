/**
 * Backend editor constants and helpers shared by AddInstanceModal and the
 * intent form (U-003). Lives outside the component file so react-refresh
 * fast-refresh keeps working for BackendConfigFields.
 */

import { Cpu, MessageSquare, Binary, Tags, Search, AudioLines, Scale } from 'lucide-react';
import { BackendType, LlamaCppSplitMode, SpecType } from '@/api/types';

export type PrimaryBackend =
  | 'llamacpp'
  | 'huggingface'
  | 'sglang'
  | 'vllm'
  // Single-purpose GGML speech runtimes: one mode each, no mode dropdown.
  | 'whispercpp'
  | 'nemospeech';

export type LlamaCppMode = 'llm' | 'embedding' | 'reranker' | 'decision';
export type HuggingFaceMode = 'causal' | 'classifier' | 'embedding' | 'audio' | 'decision';

export type ModeOption = {
  value: string;
  label: string;
  icon: typeof Cpu;
  description: string;
};

/**
 * The audio backends and the optional OpenAI transcription request fields each
 * one honours. Single source for the note under the backend selector; the host's
 * OPENAI_OPTIONAL_FIELDS / WHISPER_ONLY_FIELDS / NEMO_ONLY_FIELDS groups and
 * solar-control's BACKEND_FIELD_OWNERS are the server-side counterparts.
 *
 * `honoured` names the mapping when the request field is not forwarded under its
 * own name; `notHonoured` fields are accepted and dropped unless the entry names
 * a refusal (whisper.cpp's `vad=true`).
 */
export type AudioBackendType = 'whispercpp' | 'nemospeech' | 'huggingface_audio';

export interface AudioRequestFieldSupport {
  honoured: string[];
  notHonoured: string[];
}

export const AUDIO_REQUEST_FIELD_SUPPORT: Record<AudioBackendType, AudioRequestFieldSupport> = {
  whispercpp: {
    honoured: [
      'keywords → prompt',
      'languages (one entry) → language',
      'prompt',
      'language',
      'timestamp_granularities[] (verbose_json; words always emitted)',
      'temperature_inc',
      'carry_initial_prompt',
      'suppress_non_speech',
    ],
    notHonoured: [
      'vad (true is refused on whisper.cpp; false is accepted and dropped)',
      'chunking_strategy',
      'include[]',
      'diarization',
      'automatic_punctuation',
      'verbatim',
      'profanity_filter',
      'speech_contexts',
      'max_speaker_count',
    ],
  },
  nemospeech: {
    honoured: [
      'keywords → speech_contexts',
      'languages (one entry) → language',
      'prompt',
      'language',
      'timestamp_granularities[] (verbose_json, diarized_json)',
      'diarization',
      'automatic_punctuation',
      'verbatim',
      'profanity_filter',
      'speech_contexts',
    ],
    notHonoured: [
      'chunking_strategy',
      'include[]',
      'temperature_inc',
      'carry_initial_prompt',
      'suppress_non_speech',
      'vad',
      // nemo-speech documents this as a deprecated compatibility field it
      // ignores; speaker capacity comes from the loaded Sortformer model.
      'max_speaker_count',
    ],
  },
  huggingface_audio: {
    honoured: [
      'keywords → prompt',
      'languages (one entry) → language',
      'prompt',
      'language',
      'timestamp_granularities[] (verbose_json; word adds a second pass)',
    ],
    notHonoured: [
      'chunking_strategy',
      'include[]',
      'temperature_inc',
      'carry_initial_prompt',
      'suppress_non_speech',
      'vad',
      'diarization',
      'automatic_punctuation',
      'verbatim',
      'profanity_filter',
      'speech_contexts',
      'max_speaker_count',
    ],
  },
};

export const LLAMACPP_MODES: ModeOption[] = [
  { value: 'llm', label: 'Text Generation', icon: MessageSquare, description: 'Chat & text completion' },
  { value: 'embedding', label: 'Embedding', icon: Binary, description: 'Vector embeddings' },
  { value: 'reranker', label: 'Reranker', icon: Search, description: 'Document reranking' },
  { value: 'decision', label: 'Decision', icon: Scale, description: 'Typed questions with probabilities' },
];

export const HUGGINGFACE_MODES: ModeOption[] = [
  { value: 'causal', label: 'Causal LM', icon: MessageSquare, description: 'Text generation models' },
  { value: 'classifier', label: 'Classifier', icon: Tags, description: 'Sequence classification' },
  { value: 'embedding', label: 'Embedding', icon: Binary, description: 'Embedding models' },
  {
    value: 'audio',
    label: 'Audio Transcription',
    icon: AudioLines,
    description: 'Speech-to-text models',
  },
  {
    value: 'decision',
    label: 'Decision',
    icon: Scale,
    description: 'Typed questions with probabilities',
  },
];

export const DEVICE_OPTIONS = ['auto', 'cuda', 'mps', 'cpu'];
export const DTYPE_OPTIONS = ['auto', 'float16', 'bfloat16', 'float32'];

export const SPLIT_MODE_OPTIONS: { value: LlamaCppSplitMode; label: string }[] = [
  { value: 'none', label: 'none — single GPU (main_gpu)' },
  { value: 'layer', label: 'layer — split layers and KV (llama.cpp default)' },
  { value: 'row', label: 'row — split weights by row' },
  { value: 'tensor', label: 'tensor — split weights and KV (experimental)' },
];

export const SPEC_TYPE_OPTIONS: { value: SpecType; label: string; description: string }[] = [
  {
    value: 'draft-mtp',
    label: 'MTP heads (draft-mtp)',
    description: "Drafts with the served model's own Multi Token Prediction heads. No extra model to load.",
  },
  {
    value: 'draft-dspark',
    label: 'DSpark draft model (draft-dspark)',
    description:
      'Drafts a whole block per step with a separate DSpark GGUF trained for this exact target model. Higher acceptance than MTP, but the draft model has to be downloaded alongside the model.',
  },
];

// llama.cpp clamps the block size to the one the draft model was trained for,
// so 7 only matters for the published block7 DSpark drafters; a smaller
// drafter silently gets its own size.
export const SPEC_TYPE_DEFAULT_N_MAX: Record<SpecType, number> = {
  'draft-mtp': 2,
  'draft-dspark': 7,
};

/**
 * Switch the speculative decoding implementation, dropping the fields that do
 * not belong to the new one. Each type has its own sensible block size, and
 * only draft-dspark loads a draft model, so leaving the previous values behind
 * would submit a config the host rejects.
 */
export const applySpecType = (config: Record<string, any>, specType: SpecType | ''): Record<string, any> => {
  const next = { ...config };
  delete next.spec_type;
  delete next.spec_draft_n_max;
  delete next.spec_draft_model;
  delete next.spec_draft_conf_min;

  if (!specType) return next;

  next.spec_type = specType;
  next.spec_draft_n_max = SPEC_TYPE_DEFAULT_N_MAX[specType];
  if (specType === 'draft-dspark') {
    next.spec_draft_model = config.spec_draft_model ?? '';
  }
  return next;
};

/**
 * Split one line of the SGLang "extra arguments" textarea into argv entries.
 *
 * solar-host spawns the backend with `subprocess.Popen(list)` and no shell,
 * so a flag and its value have to be separate entries. Splitting on bare
 * whitespace would cut inside a quoted value, so this walks the line and
 * lets quotes group instead, keeping
 * `--preferred-sampling-params '{"temperature": 1}'` as two entries with the
 * JSON intact rather than shredding it at every space.
 *
 * Unlike a shell, a quote only groups when it opens a value — at the start
 * of an entry or right after `=`. Everywhere else it is a literal character,
 * so pasting compact JSON unquoted (`--json {"a":1}`) keeps its double
 * quotes instead of having them eaten as shell syntax.
 */
const tokenizeArgLine = (line: string): string[] => {
  const tokens: string[] = [];
  let current = '';
  let started = false;
  let quote: '"' | "'" | null = null;

  for (let i = 0; i < line.length; i++) {
    const char = line[i];

    if (quote === "'") {
      // Single quotes are fully literal, as in POSIX: no escapes inside.
      if (char === "'") quote = null;
      else current += char;
      continue;
    }

    if (quote === '"') {
      if (char === '\\' && (line[i + 1] === '"' || line[i + 1] === '\\')) {
        current += line[++i];
      } else if (char === '"') {
        quote = null;
      } else {
        current += char;
      }
      continue;
    }

    const opensValue = !started || line[i - 1] === '=';
    if ((char === '"' || char === "'") && opensValue) {
      quote = char;
      started = true;
      continue;
    }
    if (char === '\\' && i + 1 < line.length) {
      current += line[++i];
      started = true;
      continue;
    }
    if (/\s/.test(char)) {
      if (started) tokens.push(current);
      current = '';
      started = false;
      continue;
    }
    current += char;
    started = true;
  }

  if (started) tokens.push(current);
  return tokens;
};

/**
 * Parse the SGLang "extra arguments" textarea into an argv list.
 *
 * One flag per line, with its value after a space. Values containing spaces
 * must be quoted, exactly as they would be on a command line.
 */
export const parseExtraArgs = (text: string): string[] =>
  text
    .split('\n')
    .flatMap((line) => tokenizeArgLine(line))
    .filter((arg) => arg.length > 0);

/**
 * Quote an argv entry so `parseExtraArgs` reads it back unchanged.
 *
 * Only entries that would otherwise be re-split or re-interpreted need it,
 * which keeps compact JSON readable in the textarea rather than wrapping
 * every value that happens to contain a double quote.
 */
const quoteArg = (arg: string): string => {
  const needsQuoting = arg === '' || /\s|\\/.test(arg) || arg.startsWith("'") || arg.startsWith('"');
  if (!needsQuoting) return arg;
  if (!arg.includes("'")) return `'${arg}'`;
  return `"${arg.replace(/([\\"])/g, '\\$1')}"`;
};

/**
 * Render an argv list back into the textarea form.
 *
 * Line boundaries are not part of the stored value, so they are rebuilt by
 * starting a new line at each flag and keeping its values alongside it —
 * otherwise reopening the form would show every token on its own line. The
 * grouping is cosmetic: `parseExtraArgs` flattens the lines again, so a
 * value that looks like a flag (`--foo -1`) still round-trips correctly, it
 * just wraps onto two lines.
 */
export const formatExtraArgs = (args: string[] | undefined | null): string => {
  const lines: string[] = [];
  for (const arg of args ?? []) {
    if (arg.startsWith('-') || lines.length === 0) lines.push(quoteArg(arg));
    else lines[lines.length - 1] += ` ${quoteArg(arg)}`;
  }
  return lines.join('\n');
};

/** Parse the SGLang "extra environment" textarea (`NAME=value` per line). */
export const parseExtraEnv = (text: string): Record<string, string> => {
  const env: Record<string, string> = {};
  for (const line of text.split('\n')) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    const eq = trimmed.indexOf('=');
    if (eq <= 0) continue;
    env[trimmed.slice(0, eq).trim()] = trimmed.slice(eq + 1).trim();
  }
  return env;
};

/** Render an environment map back into the textarea form. */
export const formatExtraEnv = (env: Record<string, string> | undefined | null): string =>
  Object.entries(env ?? {})
    .map(([name, value]) => `${name}=${value}`)
    .join('\n');

// Helper to get BackendType from selections
export const getBackendTypeFromSelection = (primary: PrimaryBackend, mode: string): BackendType => {
  if (primary === 'llamacpp') {
    return 'llamacpp';
  }
  // SGLang serves generation models only, so it has no mode selection.
  if (primary === 'sglang') {
    return 'sglang';
  }
  // vLLM likewise serves generation models only.
  if (primary === 'vllm') {
    return 'vllm';
  }
  // The two GGML speech runtimes are single-purpose, like SGLang and vLLM.
  if (primary === 'whispercpp') {
    return 'whispercpp';
  }
  if (primary === 'nemospeech') {
    return 'nemospeech';
  }
  switch (mode) {
    case 'causal':
      return 'huggingface_causal';
    case 'classifier':
      return 'huggingface_classification';
    case 'embedding':
      return 'huggingface_embedding';
    case 'audio':
      return 'huggingface_audio';
    case 'decision':
      return 'huggingface_decision';
    default:
      return 'huggingface_causal';
  }
};

// Default values for each configuration
// `forIntent` drops the fields forbidden in an intent `backend` object
// (alias, model/model_id, host, api_key — spec §4.7 / §6).
export const getDefaultConfig = (primary: PrimaryBackend, mode: string, forIntent = false): Record<string, any> => {
  const base = forIntent ? {} : { host: '0.0.0.0', api_key: 'aiops' };

  if (primary === 'llamacpp') {
    return {
      ...base,
      backend_type: 'llamacpp',
      // An intent points at a model directory, so it selects the GGUF by
      // pattern; an instance is given the resolved path directly.
      ...(forIntent ? { model_file: '' } : { model: '' }),
      mmproj: '',
      ...(forIntent ? {} : { alias: '' }),
      threads: 1,
      n_gpu_layers: 999,
      devices: '',
      split_mode: '',
      tensor_split: '',
      main_gpu: undefined,
      temp: 1,
      top_p: 1,
      top_k: 0,
      min_p: 0,
      ctx_size: 131072,
      chat_template_file: '',
      chat_template_kwargs: '',
      reasoning_budget: undefined,
      cache_type_k: '',
      cache_type_v: '',
      rope_scaling: '',
      rope_scale: undefined,
      yarn_orig_ctx: undefined,
      special: false,
      ot: '',
      model_type: mode as LlamaCppMode,
      pooling: undefined,
    };
  }

  if (primary === 'sglang') {
    return {
      ...base,
      backend_type: 'sglang',
      // Intents resolve model_source into model_path server-side.
      ...(forIntent ? {} : { model_path: '', alias: '' }),
      tp_size: 1,
      dp_size: undefined,
      context_length: undefined,
      mem_fraction_static: 0.9,
      chunked_prefill_size: undefined,
      max_running_requests: undefined,
      cuda_graph_max_bs: undefined,
      cuda_graph_max_bs_decode: undefined,
      swa_full_tokens_ratio: undefined,
      dtype: '',
      quantization: '',
      kv_cache_dtype: '',
      moe_runner_backend: '',
      speculative_algorithm: '',
      trust_remote_code: false,
      enable_hierarchical_cache: false,
      hicache_ratio: undefined,
      hicache_mem_layout: '',
      hicache_io_backend: '',
      hicache_storage_backend: '',
      hicache_storage_backend_extra_config: '',
      hicache_storage_prefetch_policy: '',
      extra_args: [],
      extra_env: {},
    };
  }

  if (primary === 'vllm') {
    return {
      ...base,
      backend_type: 'vllm',
      // Intents resolve model_source into model_path server-side.
      ...(forIntent ? {} : { model_path: '', alias: '' }),
      tensor_parallel_size: 1,
      pipeline_parallel_size: undefined,
      max_model_len: undefined,
      gpu_memory_utilization: 0.9,
      max_num_seqs: undefined,
      max_num_batched_tokens: undefined,
      dtype: '',
      quantization: '',
      kv_cache_dtype: '',
      moe_backend: '',
      trust_remote_code: false,
      enforce_eager: false,
      // Tri-state: undefined leaves the engine default (enabled on most
      // builds), so the form starts without an opinion.
      enable_prefix_caching: undefined,
      speculative_config: '',
      tool_call_parser: '',
      reasoning_parser: '',
      enable_auto_tool_choice: false,
      extra_args: [],
      extra_env: {},
    };
  }

  if (primary === 'whispercpp') {
    return {
      ...base,
      backend_type: 'whispercpp',
      // An intent selects the GGUF by pattern; an instance gets the path.
      ...(forIntent ? { model_file: '' } : { model: '' }),
      ...(forIntent ? {} : { alias: '' }),
      language: 'auto',
      threads: 4,
      device: 'auto',
    };
  }

  if (primary === 'nemospeech') {
    return {
      ...base,
      backend_type: 'nemospeech',
      ...(forIntent ? { model_file: '' } : { model: '' }),
      ...(forIntent ? {} : { alias: '' }),
      encoder: '',
      diar_model: '',
      instruction: '',
      translate_to: '',
      language: '',
      diarize: false,
      device: 'auto',
    };
  }

  // HuggingFace modes
  switch (mode) {
    case 'causal':
      return {
        ...base,
        backend_type: 'huggingface_causal',
        ...(forIntent ? {} : { model_id: '' }),
        ...(forIntent ? {} : { alias: '' }),
        device: 'auto',
        dtype: 'auto',
        max_length: 4096,
        trust_remote_code: false,
        use_flash_attention: false,
      };
    case 'classifier':
      return {
        ...base,
        backend_type: 'huggingface_classification',
        ...(forIntent ? {} : { model_id: '' }),
        ...(forIntent ? {} : { alias: '' }),
        device: 'auto',
        dtype: 'auto',
        max_length: 512,
        labels: [],
        trust_remote_code: false,
      };
    case 'embedding':
      return {
        ...base,
        backend_type: 'huggingface_embedding',
        ...(forIntent ? {} : { model_id: '' }),
        ...(forIntent ? {} : { alias: '' }),
        device: 'auto',
        dtype: 'auto',
        max_length: 512,
        normalize_embeddings: true,
        trust_remote_code: false,
      };
    case 'audio':
      return {
        ...base,
        backend_type: 'huggingface_audio',
        // An intent pulls the snapshot itself, so it names the files to keep.
        ...(forIntent ? { file_filters: [] } : { model_id: '' }),
        ...(forIntent ? {} : { alias: '' }),
        device: 'auto',
        dtype: 'auto',
        language: '',
        // 30 s is the window Whisper was trained on; longer audio is chunked.
        chunk_length_s: 30,
        batch_size: 8,
        trust_remote_code: false,
      };
    case 'decision':
      return {
        ...base,
        backend_type: 'huggingface_decision',
        // An intent pulls the snapshot itself, so it names the files to keep.
        ...(forIntent ? { file_filters: [] } : { model_id: '' }),
        ...(forIntent ? {} : { alias: '' }),
        device: 'auto',
        dtype: 'auto',
        trust_remote_code: false,
        decision_config: '',
      };
    default:
      return base;
  }
};

/**
 * Strip empty-string optional llama.cpp fields so the backend receives None
 * and llama-server uses its own defaults (shared by AddInstanceModal and the
 * intent form).
 */
export const stripEmptyOptionalFields = (config: Record<string, any>): Record<string, any> => {
  const next = { ...config };
  for (const field of [
    'cache_type_k',
    'cache_type_v',
    'rope_scaling',
    'chat_template_file',
    'chat_template_kwargs',
    'reasoning',
    'ot',
    'mmproj',
    'model_file',
    'pooling',
    'devices',
    'split_mode',
    'tensor_split',
    // SGLang / vLLM: an omitted flag means "the engine's own default", so an
    // empty string must not be sent as an explicit value.
    'quantization',
    'kv_cache_dtype',
    'moe_runner_backend',
    'speculative_algorithm',
    'hicache_mem_layout',
    'hicache_io_backend',
    'hicache_storage_backend',
    'hicache_storage_backend_extra_config',
    'hicache_storage_prefetch_policy',
    'moe_backend',
    'speculative_config',
    'tool_call_parser',
    'reasoning_parser',
    // Audio backends: an empty language means "detect", and an empty
    // encoder / diarizer path means the release ships none.
    'language',
    'encoder',
    'diar_model',
    'instruction',
    'translate_to',
    // HuggingFace decision: an empty path means the repo's own decision.json.
    'decision_config',
  ]) {
    if (!next[field]) delete next[field];
  }

  // 'dtype' is shared: HuggingFace treats 'auto' as a real value, SGLang and
  // vLLM have no such token and want the flag omitted instead.
  if ((next.backend_type === 'sglang' || next.backend_type === 'vllm') && !next.dtype) delete next.dtype;

  if (Array.isArray(next.extra_args) && next.extra_args.length === 0) delete next.extra_args;
  if (next.extra_env && typeof next.extra_env === 'object' && Object.keys(next.extra_env).length === 0) {
    delete next.extra_env;
  }

  // A decision config takes no generation-only llama.cpp flags (the shared
  // form hides them for that mode). Embedding and reranker configs keep them:
  // llama-server accepts those flags for any model type and the host passes
  // them through unchanged.
  if (next.backend_type === 'llamacpp' && next.model_type === 'decision') {
    delete next.special;
    delete next.chat_template_file;
    delete next.chat_template_kwargs;
    delete next.reasoning;
    delete next.reasoning_budget;
  }
  if (next.backend_type === 'llamacpp' && next.model_type) {
    if (next.model_type !== 'embedding') delete next.pooling;
    if (next.model_type !== 'llm' && next.model_type !== 'decision') {
      delete next.mmproj;
      delete next.mmproj_offload;
    }
  }

  // Speculative decoding is a generation-only feature and each type takes a
  // different set of flags; the host rejects the ones that do not belong.
  if (!next.spec_type || (next.model_type && next.model_type !== 'llm')) {
    delete next.spec_type;
    delete next.spec_draft_n_max;
    delete next.spec_draft_model;
    delete next.spec_draft_conf_min;
  } else if (next.spec_type !== 'draft-dspark') {
    delete next.spec_draft_model;
    delete next.spec_draft_conf_min;
  } else if (next.spec_draft_conf_min === '' || next.spec_draft_conf_min === null) {
    delete next.spec_draft_conf_min;
  }

  if (Array.isArray(next.file_filters) && next.file_filters.length === 0) delete next.file_filters;
  return next;
};
