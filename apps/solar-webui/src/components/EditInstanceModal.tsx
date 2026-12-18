import { useState } from 'react';
import { X, MessageSquare, Tags, Binary, Search, Zap, Rocket, Mic, AudioLines, Scale } from 'lucide-react';
import {
  Instance,
  InstanceConfig,
  getBackendType,
  getFullModelLabel,
  isLlamaCppConfig,
  isHuggingFaceCausalConfig,
  isHuggingFaceClassificationConfig,
  isHuggingFaceEmbeddingConfig,
  isHuggingFaceAudioConfig,
  isHuggingFaceDecisionConfig,
  isAudioConfig,
  isWhisperCppConfig,
  isNemoSpeechConfig,
  isSglangConfig,
  isVllmConfig,
  LlamaCppConfig,
  HuggingFaceCausalConfig,
  HuggingFaceClassificationConfig,
  HuggingFaceEmbeddingConfig,
  HuggingFaceAudioConfig,
  HuggingFaceDecisionConfig,
  WhisperCppConfig,
  NemoSpeechConfig,
  SglangConfig,
  VllmConfig,
} from '@/api/types';
import { SPLIT_MODE_OPTIONS, stripEmptyOptionalFields } from '@/lib/backendConfig';
import { SglangConfigFields } from './SglangConfigFields';
import { VllmConfigFields } from './VllmConfigFields';
import { SpeculativeDecodingFields } from './SpeculativeDecodingFields';

interface EditInstanceModalProps {
  instance: Instance;
  hostId: string;
  onClose: () => void;
  onUpdate: (hostId: string, instanceId: string, config: InstanceConfig) => Promise<void>;
}

const DEVICE_OPTIONS = ['auto', 'cuda', 'mps', 'cpu'];
const DTYPE_OPTIONS = ['auto', 'float16', 'bfloat16', 'float32'];

// Generation-only flags a decision model never uses; the form hides them for
// that mode, so a config saved as decision must not carry them. Embedding and
// reranker configs keep them (llama-server accepts them for any model type).
const LLAMA_DECISION_ONLY_FIELDS = [
  'special',
  'chat_template_file',
  'chat_template_kwargs',
  'reasoning',
  'reasoning_budget',
] as const;

const LLAMA_LLM_ONLY_FIELDS = ['spec_type', 'spec_draft_n_max', 'spec_draft_model', 'spec_draft_conf_min'] as const;

const BackendIcon = ({ config }: { config: InstanceConfig }) => {
  const backendType = getBackendType(config);

  if (isLlamaCppConfig(config)) {
    const llamaConfig = config as LlamaCppConfig;
    switch (llamaConfig.model_type) {
      case 'embedding':
        return <Binary size={18} className="text-nord-15" />;
      case 'reranker':
        return <Search size={18} className="text-nord-12" />;
      case 'decision':
        return <Scale size={18} className="text-nord-6" />;
      default:
        return <MessageSquare size={18} className="text-nord-10" />;
    }
  }

  switch (backendType) {
    case 'huggingface_causal':
      return <MessageSquare size={18} className="text-nord-14" />;
    case 'huggingface_classification':
      return <Tags size={18} className="text-nord-13" />;
    case 'huggingface_embedding':
      return <Binary size={18} className="text-nord-15" />;
    case 'huggingface_audio':
      return <AudioLines size={18} className="text-nord-9" />;
    case 'huggingface_decision':
      return <Scale size={18} className="text-nord-6" />;
    case 'whispercpp':
      return <Mic size={18} className="text-nord-4" />;
    case 'nemospeech':
      return <AudioLines size={18} className="text-nord-11" />;
    case 'sglang':
      return <Zap size={18} className="text-nord-7" />;
    case 'vllm':
      return <Rocket size={18} className="text-nord-12" />;
    default:
      return <MessageSquare size={18} className="text-nord-4" />;
  }
};

export function EditInstanceModal({ instance, hostId, onClose, onUpdate }: EditInstanceModalProps) {
  const [loading, setLoading] = useState(false);
  const [formData, setFormData] = useState<InstanceConfig>(() => {
    // Initialize with correct backend_type and special handling
    if (isLlamaCppConfig(instance.config)) {
      return {
        ...instance.config,
        backend_type: 'llamacpp',
        special: (instance.config as LlamaCppConfig).special ?? false,
        model_type: (instance.config as LlamaCppConfig).model_type || 'llm',
        pooling: (instance.config as LlamaCppConfig).pooling,
      } as LlamaCppConfig;
    }
    return { ...instance.config } as InstanceConfig;
  });

  // Handle labels as comma-separated string
  const [labelsInput, setLabelsInput] = useState(() => {
    if (isHuggingFaceClassificationConfig(instance.config)) {
      return (instance.config as HuggingFaceClassificationConfig).labels?.join(', ') || '';
    }
    return '';
  });

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();

    // Validate required fields based on backend type
    if (isSglangConfig(formData)) {
      if (!(formData as SglangConfig).model_path || !formData.alias) {
        alert('Model Path and Alias are required');
        return;
      }
    } else if (isVllmConfig(formData)) {
      if (!(formData as VllmConfig).model_path || !formData.alias) {
        alert('Model Path and Alias are required');
        return;
      }
    } else if (isLlamaCppConfig(formData)) {
      if (!(formData as LlamaCppConfig).model || !formData.alias) {
        alert('Model Path and Alias are required');
        return;
      }
    } else if (isWhisperCppConfig(formData)) {
      if (!(formData as WhisperCppConfig).model || !formData.alias) {
        alert('Model Path and Alias are required');
        return;
      }
    } else if (isNemoSpeechConfig(formData)) {
      if (!(formData as NemoSpeechConfig).model || !formData.alias) {
        alert('Decoder GGUF and Alias are required');
        return;
      }
      // The host's check_diarizer rejects diarization without a diarizer, and
      // stripEmptyOptionalFields drops the empty path before the request, so say
      // it here instead of letting the server answer 422 — the intent form's rule.
      const nemoConfig = formData as NemoSpeechConfig;
      if (nemoConfig.diarize && !(nemoConfig.diar_model ?? '').trim()) {
        alert('a diarizer model is required for diarization');
        return;
      }
    } else {
      if (!(formData as HuggingFaceCausalConfig).model_id || !formData.alias) {
        alert('Model ID and Alias are required');
        return;
      }
    }

    // Parse labels for classification models
    let finalConfig = { ...formData };
    if (isHuggingFaceClassificationConfig(formData) && labelsInput.trim()) {
      (finalConfig as HuggingFaceClassificationConfig).labels = labelsInput
        .split(',')
        .map((l) => l.trim())
        .filter((l) => l);
    }

    // Strip empty strings from optional fields so the backend receives None
    // and llama.cpp uses its own defaults. Shared with the add/intent form so
    // the two editors cannot submit differently shaped configs.
    if (
      isLlamaCppConfig(formData) ||
      isSglangConfig(formData) ||
      isVllmConfig(formData) ||
      isAudioConfig(formData) ||
      isHuggingFaceDecisionConfig(formData)
    ) {
      finalConfig = stripEmptyOptionalFields(finalConfig as Record<string, any>) as InstanceConfig;
    }

    setLoading(true);
    try {
      await onUpdate(hostId, instance.id, finalConfig);
      onClose();
    } catch (error: any) {
      console.error('Failed to update instance:', error);
      alert(`Failed to update instance: ${error.response?.data?.detail || error.message}`);
    } finally {
      setLoading(false);
    }
  };

  const handleChange = (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => {
    const { name, value, type } = e.target;
    const checked = (e.target as HTMLInputElement).checked;

    setFormData((prev) => {
      const next: Record<string, any> = {
        ...prev,
        [name]:
          type === 'number' ? (value === '' ? undefined : parseFloat(value)) : type === 'checkbox' ? checked : value,
      };
      // A decision model hides the generation-only llama.cpp flags, so
      // switching to one drops their stale values. Speculative decoding is
      // LLM-only, and pooling / mmproj are dropped for the modes that do not
      // take them.
      if (name === 'model_type' && isLlamaCppConfig(prev)) {
        if (value === 'decision') {
          for (const field of LLAMA_DECISION_ONLY_FIELDS) delete next[field];
        }
        if (value !== 'llm') {
          for (const field of LLAMA_LLM_ONLY_FIELDS) delete next[field];
        }
        if (value !== 'embedding') delete next.pooling;
        if (value !== 'llm' && value !== 'decision') {
          delete next.mmproj;
          delete next.mmproj_offload;
        }
      }
      return next as InstanceConfig;
    });
  };

  return (
    <div className="fixed inset-0 bg-black bg-opacity-70 flex items-center justify-center z-50 p-4">
      <div className="bg-nord-1 rounded-lg shadow-2xl max-w-2xl w-full max-h-[90vh] overflow-y-auto border border-nord-3">
        {/* Header */}
        <div className="flex items-center justify-between p-4 border-b border-nord-3 sticky top-0 bg-nord-1 z-10">
          <div className="flex items-center gap-2">
            <BackendIcon config={instance.config} />
            <h2 className="text-xl font-bold text-nord-6">Edit {getFullModelLabel(instance.config)} Instance</h2>
          </div>
          <button onClick={onClose} className="p-1 hover:bg-nord-2 rounded transition-colors text-nord-4">
            <X size={20} />
          </button>
        </div>

        {/* Info Banner */}
        <div className="p-4 bg-nord-13 bg-opacity-20 border-b border-nord-13">
          <p className="text-sm text-nord-13">
            ⚠️ Instance must be stopped to edit configuration. Changes take effect on next start.
          </p>
        </div>

        {/* Form */}
        <form onSubmit={handleSubmit} className="p-6 space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Backend-specific fields */}
            {isVllmConfig(formData) ? (
              <VllmConfigFields
                value={formData as Record<string, any>}
                onChange={(next) => setFormData(next as InstanceConfig)}
                showAlias
                showModelFields
                idPrefix="edit-vllm"
              />
            ) : isSglangConfig(formData) ? (
              <SglangConfigFields
                value={formData as Record<string, any>}
                onChange={(next) => setFormData(next as InstanceConfig)}
                showAlias
                showModelFields
                idPrefix="edit-sglang"
              />
            ) : isLlamaCppConfig(formData) ? (
              /* llama.cpp specific fields */
              <>
                {/* Model Path */}
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">
                    Model Path <span className="text-nord-11">*</span>
                  </label>
                  <input
                    type="text"
                    name="model"
                    value={(formData as LlamaCppConfig).model}
                    onChange={handleChange}
                    placeholder="/path/to/model.gguf"
                    required
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>

                {/* Multimodal projector (vision) */}
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">Multimodal projector (Optional)</label>
                  <input
                    type="text"
                    name="mmproj"
                    value={(formData as LlamaCppConfig).mmproj || ''}
                    onChange={handleChange}
                    placeholder="/path/to/mmproj.gguf"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                  <p className="text-xs text-nord-4 mt-1">
                    Passed to llama-server as <code>--mmproj</code> for vision-capable models and image-capable decision
                    models.
                  </p>
                </div>

                {/* Multimodal projector GPU offload — only when mmproj is set */}
                {(formData as LlamaCppConfig).mmproj && (
                  <div className="md:col-span-2">
                    <label className="block text-sm font-medium text-nord-4 mb-1">Projector GPU Offload</label>
                    <select
                      name="mmproj_offload"
                      value={(formData as LlamaCppConfig).mmproj_offload === false ? 'false' : 'true'}
                      onChange={(e) => setFormData((prev) => ({ ...prev, mmproj_offload: e.target.value === 'true' }))}
                      className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                    >
                      <option value="true">GPU (default)</option>
                      <option value="false">CPU</option>
                    </select>
                    <p className="text-xs text-nord-4 mt-1">
                      Where to run the multimodal projector. Disabling passes <code>--no-mmproj-offload</code>.
                    </p>
                  </div>
                )}

                {/* Special Flag - hidden for decision mode */}
                {(formData as LlamaCppConfig).model_type !== 'decision' && (
                  <div className="md:col-span-2 flex items-start gap-3">
                    <div className="flex items-center gap-2">
                      <input
                        type="checkbox"
                        id="special"
                        name="special"
                        checked={!!(formData as LlamaCppConfig).special}
                        onChange={handleChange}
                        className="h-4 w-4 rounded border-nord-3 bg-nord-1 text-nord-10 focus:ring-nord-10"
                      />
                    </div>
                    <div>
                      <label htmlFor="special" className="block text-sm font-medium text-nord-4 mb-1">
                        Enable --special flag
                      </label>
                      <p className="text-xs text-nord-4">
                        When enabled, llama-server will be started with the <code>--special</code> flag.
                      </p>
                    </div>
                  </div>
                )}

                {/* Override Tensor (ot) */}
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">Override Tensor (ot) (Optional)</label>
                  <input
                    type="text"
                    name="ot"
                    value={(formData as LlamaCppConfig).ot || ''}
                    onChange={handleChange}
                    placeholder="Override tensor string"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                  <p className="text-xs text-nord-4 mt-1">
                    Override tensor string passed to llama-server as <code>-ot</code> flag.
                  </p>
                </div>

                {/* Model Type */}
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">Model Type</label>
                  <select
                    name="model_type"
                    value={(formData as LlamaCppConfig).model_type || 'llm'}
                    onChange={handleChange}
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  >
                    <option value="llm">LLM</option>
                    <option value="embedding">Embedding</option>
                    <option value="reranker">Reranker</option>
                    <option value="decision">Decision</option>
                  </select>
                  <p className="text-xs text-nord-4 mt-1">
                    Select the model type. Embedding and Reranker models will add the respective flags to llama-server;
                    Decision models are detected from the GGUF metadata.
                  </p>
                </div>

                {/* Pooling */}
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">Pooling (Optional)</label>
                  <select
                    name="pooling"
                    value={(formData as LlamaCppConfig).pooling || ''}
                    onChange={handleChange}
                    disabled={(formData as LlamaCppConfig).model_type !== 'embedding'}
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent disabled:opacity-50 disabled:cursor-not-allowed"
                  >
                    <option value="">Default - Unspecified</option>
                    <option value="none">None</option>
                    <option value="mean">Mean</option>
                    <option value="cls">CLS</option>
                    <option value="last">Last</option>
                    <option value="rank">Rank</option>
                  </select>
                  <p className="text-xs text-nord-4 mt-1">
                    Pooling strategy for embedding models. Only valid when Model Type is set to Embedding.
                  </p>
                </div>

                {/* Alias */}
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">
                    Alias <span className="text-nord-11">*</span>
                  </label>
                  <input
                    type="text"
                    name="alias"
                    value={formData.alias}
                    onChange={handleChange}
                    placeholder="model-name:size"
                    required
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>

                {/* Chat Template File - hidden for decision mode */}
                {(formData as LlamaCppConfig).model_type !== 'decision' && (
                  <div className="md:col-span-2">
                    <label className="block text-sm font-medium text-nord-4 mb-1">Chat Template File (Optional)</label>
                    <input
                      type="text"
                      name="chat_template_file"
                      value={(formData as LlamaCppConfig).chat_template_file || ''}
                      onChange={handleChange}
                      placeholder="/path/to/template.jinja"
                      className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                    />
                  </div>
                )}

                {/* Chat Template Kwargs - hidden for decision mode */}
                {(formData as LlamaCppConfig).model_type !== 'decision' && (
                  <div className="md:col-span-2">
                    <label className="block text-sm font-medium text-nord-4 mb-1">
                      Chat Template Kwargs (Optional)
                    </label>
                    <input
                      type="text"
                      name="chat_template_kwargs"
                      value={(formData as LlamaCppConfig).chat_template_kwargs || ''}
                      onChange={handleChange}
                      placeholder='{"enable_thinking":true}'
                      className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent font-mono text-sm"
                    />
                    <p className="text-xs text-nord-4 mt-1">
                      JSON string passed to llama-server as <code>--chat-template-kwargs</code>.
                    </p>
                  </div>
                )}

                {/* Reasoning - hidden for decision mode */}
                {(formData as LlamaCppConfig).model_type !== 'decision' && (
                  <div className="md:col-span-2">
                    <label className="block text-sm font-medium text-nord-4 mb-1">Reasoning (Optional)</label>
                    <select
                      name="reasoning"
                      value={(formData as LlamaCppConfig).reasoning || ''}
                      onChange={handleChange}
                      className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                    >
                      <option value="">Default (not set)</option>
                      <option value="on">On</option>
                      <option value="off">Off</option>
                      <option value="auto">Auto (detect from template)</option>
                    </select>
                    <p className="text-xs text-nord-4 mt-1">
                      Passed as <code>--reasoning</code>. Controls thinking/reasoning mode for models that support it.
                    </p>
                  </div>
                )}

                {/* Reasoning Budget - hidden for decision mode */}
                {(formData as LlamaCppConfig).model_type !== 'decision' && (
                  <div className="md:col-span-2">
                    <label className="block text-sm font-medium text-nord-4 mb-1">Reasoning Budget (Optional)</label>
                    <input
                      type="number"
                      name="reasoning_budget"
                      value={(formData as LlamaCppConfig).reasoning_budget ?? ''}
                      onChange={handleChange}
                      placeholder="-1 = unrestricted, 0 = disable, blank = omit"
                      min="-1"
                      step="1"
                      className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                    />
                    <p className="text-xs text-nord-4 mt-1">
                      Passed as <code>--reasoning-budget</code>. Use <code>-1</code> for unrestricted, <code>0</code> to
                      disable thinking. Leave blank to omit.
                    </p>
                  </div>
                )}

                {/* Speculative decoding - LLM only */}
                {(formData as LlamaCppConfig).model_type === 'llm' && (
                  <SpeculativeDecodingFields
                    value={formData as Record<string, any>}
                    onChange={(next) => setFormData(next as InstanceConfig)}
                    idPrefix="edit"
                  />
                )}

                {/* Threads */}
                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Threads</label>
                  <input
                    type="number"
                    name="threads"
                    value={(formData as LlamaCppConfig).threads}
                    onChange={handleChange}
                    min="1"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>

                {/* GPU Layers */}
                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">GPU Layers</label>
                  <input
                    type="number"
                    name="n_gpu_layers"
                    value={(formData as LlamaCppConfig).n_gpu_layers}
                    onChange={handleChange}
                    min="0"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>

                {/* Multi-GPU: devices */}
                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Devices</label>
                  <input
                    type="text"
                    name="devices"
                    value={(formData as LlamaCppConfig).devices || ''}
                    onChange={handleChange}
                    placeholder="CUDA0,CUDA1"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent font-mono text-sm"
                  />
                  <p className="text-xs text-nord-4 mt-1">
                    Which GPUs to offload to (<code>--device</code>). Comma-separated, blank uses all of them.
                  </p>
                </div>

                {/* Multi-GPU: split mode */}
                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Split Mode</label>
                  <select
                    name="split_mode"
                    value={(formData as LlamaCppConfig).split_mode || ''}
                    onChange={handleChange}
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  >
                    <option value="">Default</option>
                    {SPLIT_MODE_OPTIONS.map((option) => (
                      <option key={option.value} value={option.value}>
                        {option.label}
                      </option>
                    ))}
                  </select>
                  <p className="text-xs text-nord-4 mt-1">
                    How the model is split across GPUs (<code>--split-mode</code>).
                  </p>
                </div>

                {/* Multi-GPU: tensor split */}
                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Tensor Split</label>
                  <input
                    type="text"
                    name="tensor_split"
                    value={(formData as LlamaCppConfig).tensor_split || ''}
                    onChange={handleChange}
                    placeholder="3,1"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent font-mono text-sm"
                  />
                  <p className="text-xs text-nord-4 mt-1">
                    Proportion of the model per GPU (<code>--tensor-split</code>), e.g. <code>3,1</code> puts three
                    quarters on the first GPU.
                  </p>
                </div>

                {/* Multi-GPU: main GPU */}
                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Main GPU</label>
                  <input
                    type="number"
                    name="main_gpu"
                    value={(formData as LlamaCppConfig).main_gpu ?? ''}
                    onChange={handleChange}
                    placeholder="Blank = omit"
                    min="0"
                    step="1"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                  <p className="text-xs text-nord-4 mt-1">
                    GPU index (<code>--main-gpu</code>) holding the model with split mode <code>none</code>, or the KV
                    cache with <code>row</code>.
                  </p>
                </div>

                {/* Context Size */}
                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Context Size</label>
                  <input
                    type="number"
                    name="ctx_size"
                    value={(formData as LlamaCppConfig).ctx_size}
                    onChange={handleChange}
                    min="512"
                    step="512"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>

                {/* KV Cache Type K */}
                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Cache Type K</label>
                  <select
                    name="cache_type_k"
                    value={(formData as LlamaCppConfig).cache_type_k || ''}
                    onChange={handleChange}
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  >
                    <option value="">Default</option>
                    <option value="f32">f32</option>
                    <option value="f16">f16</option>
                    <option value="bf16">bf16</option>
                    <option value="q8_0">q8_0</option>
                    <option value="q4_0">q4_0</option>
                    <option value="q4_1">q4_1</option>
                    <option value="iq4_nl">iq4_nl</option>
                    <option value="q5_0">q5_0</option>
                    <option value="q5_1">q5_1</option>
                  </select>
                  <p className="text-xs text-nord-4 mt-1">
                    KV cache quantization for keys (<code>-ctk</code>).
                  </p>
                </div>

                {/* KV Cache Type V */}
                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Cache Type V</label>
                  <select
                    name="cache_type_v"
                    value={(formData as LlamaCppConfig).cache_type_v || ''}
                    onChange={handleChange}
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  >
                    <option value="">Default</option>
                    <option value="f32">f32</option>
                    <option value="f16">f16</option>
                    <option value="bf16">bf16</option>
                    <option value="q8_0">q8_0</option>
                    <option value="q4_0">q4_0</option>
                    <option value="q4_1">q4_1</option>
                    <option value="iq4_nl">iq4_nl</option>
                    <option value="q5_0">q5_0</option>
                    <option value="q5_1">q5_1</option>
                  </select>
                  <p className="text-xs text-nord-4 mt-1">
                    KV cache quantization for values (<code>-ctv</code>).
                  </p>
                </div>

                {/* RoPE Scaling */}
                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">RoPE Scaling</label>
                  <select
                    name="rope_scaling"
                    value={(formData as LlamaCppConfig).rope_scaling || ''}
                    onChange={handleChange}
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  >
                    <option value="">Default</option>
                    <option value="none">none</option>
                    <option value="linear">linear</option>
                    <option value="yarn">yarn</option>
                  </select>
                  <p className="text-xs text-nord-4 mt-1">
                    RoPE scaling method (<code>--rope-scaling</code>).
                  </p>
                </div>

                {/* RoPE Scale */}
                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">RoPE Scale</label>
                  <input
                    type="number"
                    name="rope_scale"
                    value={(formData as LlamaCppConfig).rope_scale ?? ''}
                    onChange={handleChange}
                    placeholder="Blank = omit"
                    min="1"
                    step="0.1"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                  <p className="text-xs text-nord-4 mt-1">
                    RoPE context scaling factor (<code>--rope-scale</code>).
                  </p>
                </div>

                {/* YaRN Original Context */}
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">YaRN Original Context</label>
                  <input
                    type="number"
                    name="yarn_orig_ctx"
                    value={(formData as LlamaCppConfig).yarn_orig_ctx ?? ''}
                    onChange={handleChange}
                    placeholder="Blank = omit"
                    min="1"
                    step="1"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                  <p className="text-xs text-nord-4 mt-1">
                    Original context size for YaRN (<code>--yarn-orig-ctx</code>).
                  </p>
                </div>

                {/* Temperature */}
                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Temperature</label>
                  <input
                    type="number"
                    name="temp"
                    value={(formData as LlamaCppConfig).temp}
                    onChange={handleChange}
                    min="0"
                    max="2"
                    step="0.01"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>

                {/* Top P */}
                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Top P</label>
                  <input
                    type="number"
                    name="top_p"
                    value={(formData as LlamaCppConfig).top_p}
                    onChange={handleChange}
                    min="0"
                    max="1"
                    step="0.01"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>

                {/* Top K */}
                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Top K</label>
                  <input
                    type="number"
                    name="top_k"
                    value={(formData as LlamaCppConfig).top_k}
                    onChange={handleChange}
                    min="0"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>

                {/* Min P */}
                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Min P</label>
                  <input
                    type="number"
                    name="min_p"
                    value={(formData as LlamaCppConfig).min_p}
                    onChange={handleChange}
                    min="0"
                    max="1"
                    step="0.01"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>
              </>
            ) : isWhisperCppConfig(formData) || isNemoSpeechConfig(formData) ? (
              /* GGML speech runtimes: model path, sidecars, language, device */
              <>
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">
                    {isNemoSpeechConfig(formData) ? 'Decoder GGUF' : 'Model Path'}{' '}
                    <span className="text-nord-11">*</span>
                  </label>
                  <input
                    type="text"
                    name="model"
                    value={(formData as WhisperCppConfig | NemoSpeechConfig).model || ''}
                    onChange={handleChange}
                    placeholder={isNemoSpeechConfig(formData) ? '/path/to/decoder.gguf' : '/path/to/ggml-tiny.bin'}
                    required
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>

                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">
                    Alias <span className="text-nord-11">*</span>
                  </label>
                  <input
                    type="text"
                    name="alias"
                    value={formData.alias}
                    onChange={handleChange}
                    required
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>

                {isNemoSpeechConfig(formData) && (
                  <>
                    <div>
                      <label className="block text-sm font-medium text-nord-4 mb-1">Encoder (Optional)</label>
                      <input
                        type="text"
                        name="encoder"
                        value={(formData as NemoSpeechConfig).encoder || ''}
                        onChange={handleChange}
                        placeholder="encoder.gguf"
                        className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent font-mono text-sm"
                      />
                    </div>
                    <div>
                      <label className="block text-sm font-medium text-nord-4 mb-1">Diarizer (Optional)</label>
                      <input
                        type="text"
                        name="diar_model"
                        value={(formData as NemoSpeechConfig).diar_model || ''}
                        onChange={handleChange}
                        placeholder="sortformer.gguf"
                        className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent font-mono text-sm"
                      />
                    </div>
                    <div className="flex items-center gap-2">
                      <input
                        type="checkbox"
                        id="edit-nemo-diarize"
                        name="diarize"
                        checked={!!(formData as NemoSpeechConfig).diarize}
                        onChange={handleChange}
                        className="w-4 h-4 rounded border-nord-3 bg-nord-2 text-nord-10 focus:ring-nord-10"
                      />
                      <label htmlFor="edit-nemo-diarize" className="text-sm font-medium text-nord-4">
                        Speaker diarization
                      </label>
                    </div>
                  </>
                )}

                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Language</label>
                  <input
                    type="text"
                    name="language"
                    value={(formData as WhisperCppConfig | NemoSpeechConfig).language || ''}
                    onChange={handleChange}
                    placeholder={isNemoSpeechConfig(formData) ? 'en' : 'auto'}
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>

                {isNemoSpeechConfig(formData) && (
                  <>
                    <div>
                      <label className="block text-sm font-medium text-nord-4 mb-1">Instruction (Optional)</label>
                      <input
                        type="text"
                        name="instruction"
                        value={(formData as NemoSpeechConfig).instruction || ''}
                        onChange={handleChange}
                        placeholder="Transcribe verbatim."
                        className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                      />
                      <p className="text-xs text-nord-4 mt-1">
                        Style hint passed to nemo-speech as <code>--instruction</code>
                      </p>
                    </div>
                    <div>
                      <label className="block text-sm font-medium text-nord-4 mb-1">Translate To (Optional)</label>
                      <input
                        type="text"
                        name="translate_to"
                        value={(formData as NemoSpeechConfig).translate_to || ''}
                        onChange={handleChange}
                        placeholder="hu"
                        className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                      />
                      <p className="text-xs text-nord-4 mt-1">
                        Target language passed to nemo-speech as <code>--translate-to</code>
                      </p>
                    </div>
                  </>
                )}

                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Device</label>
                  <select
                    name="device"
                    value={(formData as WhisperCppConfig | NemoSpeechConfig).device || 'auto'}
                    onChange={handleChange}
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  >
                    <option value="auto">auto (detect)</option>
                    <option value="cpu">cpu</option>
                    {isNemoSpeechConfig(formData) && <option value="cuda">cuda</option>}
                  </select>
                </div>

                {isWhisperCppConfig(formData) && (
                  <div>
                    <label className="block text-sm font-medium text-nord-4 mb-1">Threads</label>
                    <input
                      type="number"
                      name="threads"
                      value={(formData as WhisperCppConfig).threads ?? 4}
                      onChange={handleChange}
                      min="1"
                      className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                    />
                  </div>
                )}
              </>
            ) : isHuggingFaceAudioConfig(formData) ? (
              /* HuggingFace audio: chunked transcription instead of max_length */
              <>
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">
                    Model ID <span className="text-nord-11">*</span>
                  </label>
                  <input
                    type="text"
                    name="model_id"
                    value={(formData as HuggingFaceAudioConfig).model_id || ''}
                    onChange={handleChange}
                    placeholder="openai/whisper-large-v3 or /local/path"
                    required
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>

                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">
                    Alias <span className="text-nord-11">*</span>
                  </label>
                  <input
                    type="text"
                    name="alias"
                    value={formData.alias}
                    onChange={handleChange}
                    required
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>

                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Device</label>
                  <select
                    name="device"
                    value={(formData as HuggingFaceAudioConfig).device || 'auto'}
                    onChange={handleChange}
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  >
                    {DEVICE_OPTIONS.map((d) => (
                      <option key={d} value={d}>
                        {d === 'auto' ? 'auto (detect)' : d}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Data Type</label>
                  <select
                    name="dtype"
                    value={(formData as HuggingFaceAudioConfig).dtype || 'auto'}
                    onChange={handleChange}
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  >
                    {DTYPE_OPTIONS.map((d) => (
                      <option key={d} value={d}>
                        {d === 'auto' ? 'auto (detect)' : d}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Language</label>
                  <input
                    type="text"
                    name="language"
                    value={(formData as HuggingFaceAudioConfig).language || ''}
                    onChange={handleChange}
                    placeholder="hu"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>

                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Chunk Length (s)</label>
                  <input
                    type="number"
                    name="chunk_length_s"
                    value={(formData as HuggingFaceAudioConfig).chunk_length_s ?? 30}
                    onChange={handleChange}
                    min="1"
                    step="0.5"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>

                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Batch Size</label>
                  <input
                    type="number"
                    name="batch_size"
                    value={(formData as HuggingFaceAudioConfig).batch_size ?? 8}
                    onChange={handleChange}
                    min="1"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>

                {/* Trust Remote Code */}
                <div className="flex items-start gap-3">
                  <input
                    type="checkbox"
                    id="trust_remote_code"
                    name="trust_remote_code"
                    checked={!!(formData as HuggingFaceAudioConfig).trust_remote_code}
                    onChange={handleChange}
                    className="h-4 w-4 mt-0.5 rounded border-nord-3 bg-nord-1 text-nord-10 focus:ring-nord-10"
                  />
                  <div>
                    <label htmlFor="trust_remote_code" className="block text-sm font-medium text-nord-4">
                      Trust Remote Code
                    </label>
                    <p className="text-xs text-nord-4">Allow running custom model code from HuggingFace</p>
                  </div>
                </div>
              </>
            ) : (
              /* HuggingFace specific fields */
              <>
                {/* Model ID */}
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">
                    Model ID <span className="text-nord-11">*</span>
                  </label>
                  <input
                    type="text"
                    name="model_id"
                    value={(formData as HuggingFaceCausalConfig).model_id || ''}
                    onChange={handleChange}
                    placeholder="microsoft/deberta-v3-base or /local/path"
                    required
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                  <p className="text-xs text-nord-4 mt-1">HuggingFace model ID or local path</p>
                </div>

                {/* Alias */}
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">
                    Alias <span className="text-nord-11">*</span>
                  </label>
                  <input
                    type="text"
                    name="alias"
                    value={formData.alias}
                    onChange={handleChange}
                    placeholder="classifier:deberta"
                    required
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>

                {/* Device */}
                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Device</label>
                  <select
                    name="device"
                    value={(formData as HuggingFaceCausalConfig).device || 'auto'}
                    onChange={handleChange}
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  >
                    {DEVICE_OPTIONS.map((d) => (
                      <option key={d} value={d}>
                        {d === 'auto' ? 'auto (detect)' : d}
                      </option>
                    ))}
                  </select>
                </div>

                {/* Dtype */}
                <div>
                  <label className="block text-sm font-medium text-nord-4 mb-1">Data Type</label>
                  <select
                    name="dtype"
                    value={(formData as HuggingFaceCausalConfig).dtype || 'auto'}
                    onChange={handleChange}
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  >
                    {DTYPE_OPTIONS.map((d) => (
                      <option key={d} value={d}>
                        {d === 'auto' ? 'auto (detect)' : d}
                      </option>
                    ))}
                  </select>
                </div>

                {/* Decision-specific: optional decision.json override */}
                {isHuggingFaceDecisionConfig(formData) && (
                  <div className="md:col-span-2">
                    <label className="block text-sm font-medium text-nord-4 mb-1">Decision config (Optional)</label>
                    <input
                      type="text"
                      name="decision_config"
                      value={(formData as HuggingFaceDecisionConfig).decision_config || ''}
                      onChange={handleChange}
                      placeholder="decision.json or /path/to/decision.json"
                      className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent font-mono text-sm"
                    />
                    <p className="text-xs text-nord-4 mt-1">
                      Optional path passed as <code>--decision-config</code>. A relative name resolves only inside a
                      local model directory, so a HuggingFace repo id needs an absolute path. When unset the model
                      repo&apos;s own <code>decision.json</code> / <code>decision_template.jinja</code> is used.
                    </p>
                  </div>
                )}

                {/* Max Length — audio models chunk instead of truncating, decision models have none */}
                {!isHuggingFaceAudioConfig(formData) && !isHuggingFaceDecisionConfig(formData) && (
                  <div>
                    <label className="block text-sm font-medium text-nord-4 mb-1">Max Length</label>
                    <input
                      type="number"
                      name="max_length"
                      value={(formData as HuggingFaceCausalConfig).max_length}
                      onChange={handleChange}
                      min="1"
                      className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                    />
                  </div>
                )}

                {/* Classification-specific: Labels */}
                {isHuggingFaceClassificationConfig(formData) && (
                  <div className="md:col-span-2">
                    <label className="block text-sm font-medium text-nord-4 mb-1">Labels (Optional)</label>
                    <input
                      type="text"
                      value={labelsInput}
                      onChange={(e) => setLabelsInput(e.target.value)}
                      placeholder="positive, negative, neutral"
                      className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                    />
                    <p className="text-xs text-nord-4 mt-1">
                      Comma-separated list of label names. Leave empty to use model defaults.
                    </p>
                  </div>
                )}

                {/* Embedding-specific: Normalize Embeddings */}
                {isHuggingFaceEmbeddingConfig(formData) && (
                  <div className="flex items-start gap-3">
                    <input
                      type="checkbox"
                      id="normalize_embeddings"
                      name="normalize_embeddings"
                      checked={!!(formData as HuggingFaceEmbeddingConfig).normalize_embeddings}
                      onChange={handleChange}
                      className="h-4 w-4 mt-0.5 rounded border-nord-3 bg-nord-1 text-nord-10 focus:ring-nord-10"
                    />
                    <div>
                      <label htmlFor="normalize_embeddings" className="block text-sm font-medium text-nord-4">
                        Normalize Embeddings
                      </label>
                      <p className="text-xs text-nord-4">L2 normalize output embedding vectors</p>
                    </div>
                  </div>
                )}

                {/* Trust Remote Code */}
                <div className="flex items-start gap-3">
                  <input
                    type="checkbox"
                    id="trust_remote_code"
                    name="trust_remote_code"
                    checked={!!(formData as HuggingFaceCausalConfig).trust_remote_code}
                    onChange={handleChange}
                    className="h-4 w-4 mt-0.5 rounded border-nord-3 bg-nord-1 text-nord-10 focus:ring-nord-10"
                  />
                  <div>
                    <label htmlFor="trust_remote_code" className="block text-sm font-medium text-nord-4">
                      Trust Remote Code
                    </label>
                    <p className="text-xs text-nord-4">Allow running custom model code from HuggingFace</p>
                  </div>
                </div>

                {/* Causal-specific: Flash Attention */}
                {isHuggingFaceCausalConfig(formData) && (
                  <div className="flex items-start gap-3">
                    <input
                      type="checkbox"
                      id="use_flash_attention"
                      name="use_flash_attention"
                      checked={!!(formData as HuggingFaceCausalConfig).use_flash_attention}
                      onChange={handleChange}
                      className="h-4 w-4 mt-0.5 rounded border-nord-3 bg-nord-1 text-nord-10 focus:ring-nord-10"
                    />
                    <div>
                      <label htmlFor="use_flash_attention" className="block text-sm font-medium text-nord-4">
                        Use Flash Attention 2
                      </label>
                      <p className="text-xs text-nord-4">
                        Enable Flash Attention for faster inference (requires compatible GPU)
                      </p>
                    </div>
                  </div>
                )}
              </>
            )}
          </div>

          {/* Actions */}
          <div className="flex gap-3 pt-4 border-t border-nord-3">
            <button
              type="button"
              onClick={onClose}
              disabled={loading}
              className="flex-1 px-4 py-2 bg-nord-3 text-nord-6 rounded-md hover:bg-nord-2 transition-colors disabled:opacity-50"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={loading}
              className="flex-1 px-4 py-2 bg-nord-10 text-nord-6 rounded-md hover:bg-nord-9 transition-colors disabled:opacity-50 font-medium"
            >
              {loading ? 'Saving...' : 'Save Changes'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
