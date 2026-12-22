/**
 * BackendConfigFields — shared backend editor.
 *
 * Extracted from AddInstanceModal (U-003) so the imperative instance modal and
 * the declarative intent form reuse the same backend-tabs → mode-cards →
 * per-backend-field grid logic instead of duplicating it.
 *
 * The component owns the primary-backend / mode selection state and calls
 * `onChange` with the full next value whenever anything changes:
 *   - AddInstanceModal: `value` is the whole instance formData
 *     (showAlias + showModelFields on) — alias/model live inside the object.
 *   - Intent form: `value` is the `backend` object only
 *     (both flags off) — alias/model_source are intent-level fields and must
 *     not appear inside `backend` (spec deployment-intent.md §4.7).
 */

import { useState, type ReactNode } from 'react';
import { Cpu, Brain, Zap, Rocket, AudioLines, Mic } from 'lucide-react';
import {
  PrimaryBackend,
  LlamaCppMode,
  HuggingFaceMode,
  ModeOption,
  LLAMACPP_MODES,
  HUGGINGFACE_MODES,
  DEVICE_OPTIONS,
  DTYPE_OPTIONS,
  SPLIT_MODE_OPTIONS,
  AUDIO_REQUEST_FIELD_SUPPORT,
  getDefaultConfig,
} from '@/lib/backendConfig';
import { SglangConfigFields } from './SglangConfigFields';
import { VllmConfigFields } from './VllmConfigFields';
import { SpeculativeDecodingFields } from './SpeculativeDecodingFields';

export type { PrimaryBackend, LlamaCppMode, HuggingFaceMode, ModeOption };

interface BackendConfigFieldsProps {
  /** Backend object only (no alias/model/host/api_key) for the intent form; full instance formData for AddInstanceModal. */
  value: Record<string, any>;
  onChange: (next: Record<string, any>) => void;
  /** AddInstanceModal: true; intent form: false */
  showAlias?: boolean;
  /** model path / model_id — AddInstanceModal: true; intent: false */
  showModelFields?: boolean;
  /** Intent form: true. Keeps server-derived fields out of the backend object
   *  on backend/mode switches and shows the model file selector instead of an
   *  absolute model path. */
  forIntent?: boolean;
  /** Bound through for AddInstanceModal (alias is part of its formData). */
  aliasValue?: string;
  onAliasChange?: (v: string) => void;
  /** Intent form: the intent-level model_source. The backend object must not
   *  carry it, so it is passed separately to mark the model file selector
   *  required for a pull source. */
  modelSource?: string;
  /**
   * C3: renders the validation error for a backend field next to that field.
   * Keys are the API's dotted names (e.g. `backend.mmproj`). The parent form
   * owns the error state, so it supplies the renderer.
   */
  fieldError?: (field: string) => ReactNode;
  /**
   * Backends the target host cannot run (SGLang and vLLM each need an NVIDIA
   * host with the engine installed). Rendered disabled, with the matching
   * entry of *disabledReasons* (or a generic label) as the tooltip.
   */
  disabledBackends?: PrimaryBackend[];
  disabledReasons?: Partial<Record<PrimaryBackend, string>>;
}

/** Derive the initial tab/mode selection from an existing backend object. */
function getInitialSelection(value: Record<string, any>): { primary: PrimaryBackend; mode: string } {
  const backendType = value?.backend_type;
  if (backendType === 'sglang') return { primary: 'sglang', mode: '' };
  if (backendType === 'vllm') return { primary: 'vllm', mode: '' };
  if (backendType === 'huggingface_causal') return { primary: 'huggingface', mode: 'causal' };
  if (backendType === 'huggingface_classification') return { primary: 'huggingface', mode: 'classifier' };
  if (backendType === 'huggingface_embedding') return { primary: 'huggingface', mode: 'embedding' };
  if (backendType === 'huggingface_vision') return { primary: 'huggingface', mode: 'causal' };
  if (backendType === 'huggingface_audio') return { primary: 'huggingface', mode: 'audio' };
  if (backendType === 'huggingface_decision') return { primary: 'huggingface', mode: 'decision' };
  if (backendType === 'whispercpp') return { primary: 'whispercpp', mode: '' };
  if (backendType === 'nemospeech') return { primary: 'nemospeech', mode: '' };
  const modelType = value?.model_type;
  if (modelType === 'embedding' || modelType === 'reranker' || modelType === 'decision')
    return { primary: 'llamacpp', mode: modelType };
  return { primary: 'llamacpp', mode: 'llm' };
}

export function BackendConfigFields({
  value,
  onChange,
  showAlias = false,
  showModelFields = false,
  forIntent = false,
  aliasValue,
  onAliasChange,
  modelSource,
  fieldError = () => null,
  disabledBackends = [],
  disabledReasons = {},
}: BackendConfigFieldsProps) {
  const initial = getInitialSelection(value);
  const [primaryBackend, setPrimaryBackend] = useState<PrimaryBackend>(initial.primary);
  const [llamaCppMode, setLlamaCppMode] = useState<LlamaCppMode>((initial.mode as LlamaCppMode) || 'llm');
  const [huggingFaceMode, setHuggingFaceMode] = useState<HuggingFaceMode>(
    (initial.mode as HuggingFaceMode) || 'causal',
  );
  const [labelsInput, setLabelsInput] = useState(Array.isArray(value?.labels) ? value.labels.join(', ') : '');

  const currentMode = primaryBackend === 'llamacpp' ? llamaCppMode : huggingFaceMode;

  // A pull source returns a directory, so the host and the control plane reject
  // it without a model file; marking the input required here makes that the first
  // signal instead of a server 422.
  const modelFileRequired =
    forIntent &&
    typeof modelSource === 'string' &&
    (modelSource.trim().startsWith('repo://') || modelSource.trim().startsWith('huggingface://'));

  const handlePrimaryBackendChange = (newBackend: PrimaryBackend) => {
    setPrimaryBackend(newBackend);
    const mode = newBackend === 'llamacpp' ? llamaCppMode : huggingFaceMode;
    onChange(getDefaultConfig(newBackend, mode, forIntent));
    setLabelsInput('');
  };

  const handleModeChange = (mode: string) => {
    if (primaryBackend === 'llamacpp') {
      setLlamaCppMode(mode as LlamaCppMode);
    } else {
      setHuggingFaceMode(mode as HuggingFaceMode);
    }
    // Switching modes on the same backend keeps the model identity (and the
    // alias an instance will be served under); mode-specific settings reset to
    // that mode's defaults. Switching the backend itself still clears them
    // because the backends' input sets differ.
    const preserved: Record<string, any> = {};
    const identityFields =
      primaryBackend === 'huggingface'
        ? ['model_id', 'model_source', 'file_filters', 'alias']
        : [
            'model',
            'model_source',
            'model_file',
            'file_filters',
            'alias',
            // Shared by the two projector-rendering llama.cpp modes (llm and
            // decision): stripEmptyOptionalFields drops them at submit for
            // the modes that reject them.
            'mmproj',
            'mmproj_offload',
          ];
    for (const field of identityFields) {
      if (field in value && value[field] !== undefined) {
        preserved[field] = value[field];
      }
    }
    onChange({ ...getDefaultConfig(primaryBackend, mode, forIntent), ...preserved });
    setLabelsInput('');
  };

  const handleChange = (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => {
    const { name, type } = e.target;
    const checked = (e.target as HTMLInputElement).checked;
    onChange({
      ...value,
      [name]:
        type === 'number'
          ? e.target.value === ''
            ? undefined
            : parseFloat(e.target.value)
          : type === 'checkbox'
            ? checked
            : e.target.value,
    });
  };

  // SGLang, vLLM and the two GGML speech runtimes serve one kind of model
  // each, so they contribute no mode cards.
  const singlePurpose =
    primaryBackend === 'sglang' ||
    primaryBackend === 'vllm' ||
    primaryBackend === 'whispercpp' ||
    primaryBackend === 'nemospeech';
  const modeOptions = singlePurpose ? [] : primaryBackend === 'llamacpp' ? LLAMACPP_MODES : HUGGINGFACE_MODES;
  const sglangDisabled = disabledBackends.includes('sglang');
  const vllmDisabled = disabledBackends.includes('vllm');
  const whisperDisabled = disabledBackends.includes('whispercpp');
  const nemoDisabled = disabledBackends.includes('nemospeech');
  // The optional OpenAI transcription fields each audio backend honours; the
  // note under the selector is the same constant for both surfaces.
  const audioBackend =
    primaryBackend === 'whispercpp'
      ? 'whispercpp'
      : primaryBackend === 'nemospeech'
        ? 'nemospeech'
        : primaryBackend === 'huggingface' && huggingFaceMode === 'audio'
          ? 'huggingface_audio'
          : null;
  const audioSupport = audioBackend ? AUDIO_REQUEST_FIELD_SUPPORT[audioBackend] : null;

  return (
    <div className="space-y-6">
      {/* Step 1: Primary Backend Selection */}
      <div>
        <label className="block text-sm font-medium text-nord-4 mb-3">Backend</label>
        <div className="grid grid-cols-2 gap-3">
          {/* Llama.cpp */}
          <button
            type="button"
            onClick={() => handlePrimaryBackendChange('llamacpp')}
            className={`p-4 rounded-lg border-2 transition-all text-left ${
              primaryBackend === 'llamacpp'
                ? 'border-nord-10 bg-nord-10 bg-opacity-15'
                : 'border-nord-3 hover:border-nord-4 bg-nord-2'
            }`}
          >
            <div className="flex items-center gap-3">
              <div
                className={`p-2 rounded-lg ${primaryBackend === 'llamacpp' ? 'bg-nord-10 bg-opacity-20' : 'bg-nord-3'}`}
              >
                <Cpu size={24} className={primaryBackend === 'llamacpp' ? 'text-nord-10' : 'text-nord-4'} />
              </div>
              <div>
                <div
                  className={`text-base font-semibold ${primaryBackend === 'llamacpp' ? 'text-nord-10' : 'text-nord-6'}`}
                >
                  llama.cpp
                </div>
                <div className="text-xs text-nord-4">GGUF models with llama-server</div>
              </div>
            </div>
          </button>

          {/* HuggingFace */}
          <button
            type="button"
            onClick={() => handlePrimaryBackendChange('huggingface')}
            className={`p-4 rounded-lg border-2 transition-all text-left ${
              primaryBackend === 'huggingface'
                ? 'border-nord-14 bg-nord-14 bg-opacity-15'
                : 'border-nord-3 hover:border-nord-4 bg-nord-2'
            }`}
          >
            <div className="flex items-center gap-3">
              <div
                className={`p-2 rounded-lg ${primaryBackend === 'huggingface' ? 'bg-nord-14 bg-opacity-20' : 'bg-nord-3'}`}
              >
                <Brain size={24} className={primaryBackend === 'huggingface' ? 'text-nord-14' : 'text-nord-4'} />
              </div>
              <div>
                <div
                  className={`text-base font-semibold ${primaryBackend === 'huggingface' ? 'text-nord-14' : 'text-nord-6'}`}
                >
                  HuggingFace
                </div>
                <div className="text-xs text-nord-4">Transformers models</div>
              </div>
            </div>
          </button>

          {/* SGLang */}
          <button
            type="button"
            onClick={() => handlePrimaryBackendChange('sglang')}
            disabled={sglangDisabled}
            title={sglangDisabled ? disabledReasons.sglang : undefined}
            className={`p-4 rounded-lg border-2 transition-all text-left ${
              sglangDisabled
                ? 'border-nord-3 bg-nord-2 opacity-50 cursor-not-allowed'
                : primaryBackend === 'sglang'
                  ? 'border-nord-7 bg-nord-7 bg-opacity-15'
                  : 'border-nord-3 hover:border-nord-4 bg-nord-2'
            }`}
          >
            <div className="flex items-center gap-3">
              <div
                className={`p-2 rounded-lg ${primaryBackend === 'sglang' ? 'bg-nord-7 bg-opacity-20' : 'bg-nord-3'}`}
              >
                <Zap size={24} className={primaryBackend === 'sglang' ? 'text-nord-7' : 'text-nord-4'} />
              </div>
              <div>
                <div
                  className={`text-base font-semibold ${primaryBackend === 'sglang' ? 'text-nord-7' : 'text-nord-6'}`}
                >
                  SGLang
                </div>
                <div className="text-xs text-nord-4">
                  {sglangDisabled ? (disabledReasons.sglang ?? 'Unavailable') : 'High-throughput CUDA serving'}
                </div>
              </div>
            </div>
          </button>

          {/* vLLM */}
          <button
            type="button"
            onClick={() => handlePrimaryBackendChange('vllm')}
            disabled={vllmDisabled}
            title={vllmDisabled ? disabledReasons.vllm : undefined}
            className={`p-4 rounded-lg border-2 transition-all text-left ${
              vllmDisabled
                ? 'border-nord-3 bg-nord-2 opacity-50 cursor-not-allowed'
                : primaryBackend === 'vllm'
                  ? 'border-nord-12 bg-nord-12 bg-opacity-15'
                  : 'border-nord-3 hover:border-nord-4 bg-nord-2'
            }`}
          >
            <div className="flex items-center gap-3">
              <div className={`p-2 rounded-lg ${primaryBackend === 'vllm' ? 'bg-nord-12 bg-opacity-20' : 'bg-nord-3'}`}>
                <Rocket size={24} className={primaryBackend === 'vllm' ? 'text-nord-12' : 'text-nord-4'} />
              </div>
              <div>
                <div
                  className={`text-base font-semibold ${primaryBackend === 'vllm' ? 'text-nord-12' : 'text-nord-6'}`}
                >
                  vLLM
                </div>
                <div className="text-xs text-nord-4">
                  {vllmDisabled ? (disabledReasons.vllm ?? 'Unavailable') : 'High-throughput CUDA serving'}
                </div>
              </div>
            </div>
          </button>

          {/* whisper.cpp */}
          <button
            type="button"
            onClick={() => handlePrimaryBackendChange('whispercpp')}
            disabled={whisperDisabled}
            title={whisperDisabled ? disabledReasons.whispercpp : undefined}
            className={`p-4 rounded-lg border-2 transition-all text-left ${
              whisperDisabled
                ? 'border-nord-3 bg-nord-2 opacity-50 cursor-not-allowed'
                : primaryBackend === 'whispercpp'
                  ? 'border-nord-8 bg-nord-8 bg-opacity-15'
                  : 'border-nord-3 hover:border-nord-4 bg-nord-2'
            }`}
          >
            <div className="flex items-center gap-3">
              <div
                className={`p-2 rounded-lg ${primaryBackend === 'whispercpp' ? 'bg-nord-8 bg-opacity-20' : 'bg-nord-3'}`}
              >
                <Mic size={24} className={primaryBackend === 'whispercpp' ? 'text-nord-8' : 'text-nord-4'} />
              </div>
              <div>
                <div
                  className={`text-base font-semibold ${primaryBackend === 'whispercpp' ? 'text-nord-8' : 'text-nord-6'}`}
                >
                  whisper.cpp
                </div>
                <div className="text-xs text-nord-4">
                  {whisperDisabled
                    ? (disabledReasons.whispercpp ?? 'whisper-server is not installed')
                    : 'Whisper GGUFs with whisper-server'}
                </div>
              </div>
            </div>
          </button>

          {/* NeMo-Speech.cpp */}
          <button
            type="button"
            onClick={() => handlePrimaryBackendChange('nemospeech')}
            disabled={nemoDisabled}
            title={nemoDisabled ? disabledReasons.nemospeech : undefined}
            className={`p-4 rounded-lg border-2 transition-all text-left ${
              nemoDisabled
                ? 'border-nord-3 bg-nord-2 opacity-50 cursor-not-allowed'
                : primaryBackend === 'nemospeech'
                  ? 'border-nord-11 bg-nord-11 bg-opacity-15'
                  : 'border-nord-3 hover:border-nord-4 bg-nord-2'
            }`}
          >
            <div className="flex items-center gap-3">
              <div
                className={`p-2 rounded-lg ${primaryBackend === 'nemospeech' ? 'bg-nord-11 bg-opacity-20' : 'bg-nord-3'}`}
              >
                <AudioLines size={24} className={primaryBackend === 'nemospeech' ? 'text-nord-11' : 'text-nord-4'} />
              </div>
              <div>
                <div
                  className={`text-base font-semibold ${primaryBackend === 'nemospeech' ? 'text-nord-11' : 'text-nord-6'}`}
                >
                  NeMo-Speech.cpp
                </div>
                <div className="text-xs text-nord-4">
                  {nemoDisabled
                    ? (disabledReasons.nemospeech ?? 'nemo-speech is not installed')
                    : 'Nemotron GGUFs with nemo-speech'}
                </div>
              </div>
            </div>
          </button>
        </div>
        {audioSupport && (
          <details
            data-testid="audio-request-field-support"
            className="mt-2 text-xs leading-snug text-nord-4 opacity-70"
          >
            <summary className="cursor-pointer select-none">Supported Fields</summary>
            <div data-testid="audio-request-field-body" className="mt-1 space-y-1">
              <div>
                <div>Honored:</div>
                <ul data-testid="audio-request-field-honored" className="list-disc pl-4">
                  {audioSupport.honoured.map((field) => (
                    <li key={field}>{field}</li>
                  ))}
                </ul>
              </div>
              <div>
                <div>Not honored:</div>
                <ul data-testid="audio-request-field-not-honored" className="list-disc pl-4">
                  {audioSupport.notHonoured.map((field) => (
                    <li key={field}>{field}</li>
                  ))}
                </ul>
              </div>
            </div>
          </details>
        )}
      </div>

      {/* Step 2: Mode Selection — only for backends that serve more than one */}
      {modeOptions.length > 1 && (
        <div>
          <label className="block text-sm font-medium text-nord-4 mb-3">Mode</label>
          <div className="grid grid-cols-3 gap-3">
            {modeOptions.map((option) => {
              const Icon = option.icon;
              const isSelected = currentMode === option.value;
              const accentColor = primaryBackend === 'llamacpp' ? 'nord-10' : 'nord-14';
              return (
                <button
                  key={option.value}
                  type="button"
                  onClick={() => handleModeChange(option.value)}
                  className={`p-3 rounded-lg border-2 transition-all text-center ${
                    isSelected
                      ? `border-${accentColor} bg-${accentColor} bg-opacity-10`
                      : 'border-nord-3 hover:border-nord-4 bg-nord-2'
                  }`}
                  style={
                    isSelected
                      ? {
                          borderColor: primaryBackend === 'llamacpp' ? '#81A1C1' : '#A3BE8C',
                          backgroundColor:
                            primaryBackend === 'llamacpp' ? 'rgba(129, 161, 193, 0.1)' : 'rgba(163, 190, 140, 0.1)',
                        }
                      : {}
                  }
                >
                  <Icon
                    size={22}
                    className={`mx-auto ${
                      isSelected ? (primaryBackend === 'llamacpp' ? 'text-nord-10' : 'text-nord-14') : 'text-nord-4'
                    }`}
                  />
                  <div
                    className={`mt-2 text-sm font-medium ${
                      isSelected ? (primaryBackend === 'llamacpp' ? 'text-nord-10' : 'text-nord-14') : 'text-nord-6'
                    }`}
                  >
                    {option.label}
                  </div>
                  <div className="text-xs text-nord-4 mt-1">{option.description}</div>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Configuration Fields */}
      <div className="border-t border-nord-3 pt-4">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {primaryBackend === 'vllm' ? (
            <VllmConfigFields
              value={value}
              onChange={onChange}
              showAlias={showAlias}
              showModelFields={showModelFields}
              aliasValue={aliasValue}
              onAliasChange={onAliasChange}
              fieldError={fieldError}
              idPrefix={forIntent ? 'intent-vllm' : 'add-vllm'}
            />
          ) : primaryBackend === 'sglang' ? (
            <SglangConfigFields
              value={value}
              onChange={onChange}
              showAlias={showAlias}
              showModelFields={showModelFields}
              aliasValue={aliasValue}
              onAliasChange={onAliasChange}
              fieldError={fieldError}
              idPrefix={forIntent ? 'intent-sglang' : 'add-sglang'}
            />
          ) : primaryBackend === 'llamacpp' ? (
            /* llama.cpp specific fields */
            <>
              {/* Model Path */}
              {showModelFields && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">
                    Model Path <span className="text-nord-11">*</span>
                  </label>
                  <input
                    type="text"
                    name="model"
                    value={value.model || ''}
                    onChange={handleChange}
                    placeholder="/path/to/model.gguf"
                    required
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>
              )}

              {/* Model file selector — intents point at a directory, not a file */}
              {forIntent && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">Model file</label>
                  <input
                    type="text"
                    name="model_file"
                    value={value.model_file || ''}
                    onChange={handleChange}
                    placeholder="*UD-Q4_K_XL*.gguf"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent font-mono text-sm"
                  />
                  <p className="text-xs text-nord-4 mt-1">
                    Which GGUF to serve. A filename, relative path or <code>*</code> glob, searched recursively in the
                    downloaded model directory. Leave empty to use the largest GGUF found.
                  </p>
                  {fieldError('backend.model_file')}
                </div>
              )}

              {/* Multimodal projector (vision / decision images) — LLM and decision */}
              {(llamaCppMode === 'llm' || llamaCppMode === 'decision') && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">Multimodal projector (Optional)</label>
                  <input
                    type="text"
                    name="mmproj"
                    value={value.mmproj || ''}
                    onChange={handleChange}
                    placeholder={forIntent ? 'mmproj-BF16.gguf' : '/path/to/mmproj.gguf'}
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                  <p className="text-xs text-nord-4 mt-1">
                    Passed to llama-server as <code>--mmproj</code> for vision-capable models and image-capable decision
                    models. A bare filename or glob is resolved in the model directory, same as the model file.
                  </p>
                  {fieldError('backend.mmproj')}
                </div>
              )}

              {/* Multimodal projector GPU offload — only when mmproj is set */}
              {(llamaCppMode === 'llm' || llamaCppMode === 'decision') && value.mmproj && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">Projector GPU Offload</label>
                  <select
                    name="mmproj_offload"
                    value={value.mmproj_offload === false ? 'false' : 'true'}
                    onChange={(e) => onChange({ ...value, mmproj_offload: e.target.value === 'true' })}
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

              {/* Alias */}
              {showAlias && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">
                    Alias <span className="text-nord-11">*</span>
                  </label>
                  <input
                    type="text"
                    name="alias"
                    value={aliasValue ?? value.alias ?? ''}
                    onChange={(e) => {
                      if (onAliasChange) {
                        onAliasChange(e.target.value);
                      } else {
                        onChange({ ...value, alias: e.target.value });
                      }
                    }}
                    placeholder="model-name:size"
                    required
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>
              )}

              {/* Chat Template File - only for LLM mode */}
              {llamaCppMode === 'llm' && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">Chat Template File (Optional)</label>
                  <input
                    type="text"
                    name="chat_template_file"
                    value={value.chat_template_file || ''}
                    onChange={handleChange}
                    placeholder="/path/to/template.jinja"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>
              )}

              {/* Chat Template Kwargs - only for LLM mode */}
              {llamaCppMode === 'llm' && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">Chat Template Kwargs (Optional)</label>
                  <input
                    type="text"
                    name="chat_template_kwargs"
                    value={value.chat_template_kwargs || ''}
                    onChange={handleChange}
                    placeholder='{"enable_thinking":true}'
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent font-mono text-sm"
                  />
                  <p className="text-xs text-nord-4 mt-1">
                    JSON string passed to llama-server as <code>--chat-template-kwargs</code>.
                  </p>
                  {fieldError('backend.chat_template_kwargs')}
                </div>
              )}

              {/* Reasoning - only for LLM mode */}
              {llamaCppMode === 'llm' && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">Reasoning (Optional)</label>
                  <select
                    name="reasoning"
                    value={value.reasoning || ''}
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

              {/* Reasoning Budget - only for LLM mode */}
              {llamaCppMode === 'llm' && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">Reasoning Budget (Optional)</label>
                  <input
                    type="number"
                    name="reasoning_budget"
                    value={value.reasoning_budget ?? ''}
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

              {/* Speculative decoding - only for LLM mode */}
              {llamaCppMode === 'llm' && (
                <SpeculativeDecodingFields value={value} onChange={onChange} idPrefix="add" forIntent={forIntent} />
              )}

              {/* Special Flag - only for LLM mode */}
              {llamaCppMode === 'llm' && (
                <div className="md:col-span-2 flex items-start gap-3">
                  <div className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      id="special"
                      name="special"
                      checked={!!value.special}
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
                  value={value.ot || ''}
                  onChange={handleChange}
                  placeholder="Override tensor string"
                  className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                />
                <p className="text-xs text-nord-4 mt-1">
                  Override tensor string passed to llama-server as <code>-ot</code> flag.
                </p>
              </div>

              {/* Pooling - only for embedding mode */}
              {llamaCppMode === 'embedding' && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">Pooling</label>
                  <select
                    name="pooling"
                    value={value.pooling || ''}
                    onChange={handleChange}
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  >
                    <option value="">Default - Unspecified</option>
                    <option value="none">None</option>
                    <option value="mean">Mean</option>
                    <option value="cls">CLS</option>
                    <option value="last">Last</option>
                    <option value="rank">Rank</option>
                  </select>
                  <p className="text-xs text-nord-4 mt-1">Pooling strategy for embedding models.</p>
                </div>
              )}

              {/* Threads */}
              <div>
                <label className="block text-sm font-medium text-nord-4 mb-1">Threads</label>
                <input
                  type="number"
                  name="threads"
                  value={value.threads}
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
                  value={value.n_gpu_layers}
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
                  value={value.devices || ''}
                  onChange={handleChange}
                  placeholder="CUDA0,CUDA1"
                  className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent font-mono text-sm"
                />
                <p className="text-xs text-nord-4 mt-1">
                  Which GPUs to offload to (<code>--device</code>). Comma-separated, blank uses all of them.
                </p>
                {fieldError('backend.devices')}
              </div>

              {/* Multi-GPU: split mode */}
              <div>
                <label className="block text-sm font-medium text-nord-4 mb-1">Split Mode</label>
                <select
                  name="split_mode"
                  value={value.split_mode || ''}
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
                  value={value.tensor_split || ''}
                  onChange={handleChange}
                  placeholder="3,1"
                  className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent font-mono text-sm"
                />
                <p className="text-xs text-nord-4 mt-1">
                  Proportion of the model per GPU (<code>--tensor-split</code>), e.g. <code>3,1</code> puts three
                  quarters on the first GPU.
                </p>
                {fieldError('backend.tensor_split')}
              </div>

              {/* Multi-GPU: main GPU */}
              <div>
                <label className="block text-sm font-medium text-nord-4 mb-1">Main GPU</label>
                <input
                  type="number"
                  name="main_gpu"
                  value={value.main_gpu ?? ''}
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
                  value={value.ctx_size}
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
                  value={value.cache_type_k || ''}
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
                  value={value.cache_type_v || ''}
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
                  value={value.rope_scaling || ''}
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
                  value={value.rope_scale ?? ''}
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
                  value={value.yarn_orig_ctx ?? ''}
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

              {/* LLM-specific sampling parameters */}
              {llamaCppMode === 'llm' && (
                <>
                  {/* Temperature */}
                  <div>
                    <label className="block text-sm font-medium text-nord-4 mb-1">Temperature</label>
                    <input
                      type="number"
                      name="temp"
                      value={value.temp}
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
                      value={value.top_p}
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
                      value={value.top_k}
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
                      value={value.min_p}
                      onChange={handleChange}
                      min="0"
                      max="1"
                      step="0.01"
                      className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                    />
                  </div>
                </>
              )}
            </>
          ) : primaryBackend === 'whispercpp' ? (
            /* whisper.cpp specific fields */
            <>
              {/* Model Path */}
              {showModelFields && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">
                    Model Path <span className="text-nord-11">*</span>
                  </label>
                  <input
                    type="text"
                    name="model"
                    value={value.model || ''}
                    onChange={handleChange}
                    placeholder="/path/to/ggml-tiny.bin"
                    required
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                  <p className="text-xs text-nord-4 mt-1">
                    whisper.cpp GGUF (ggml-*.bin), passed to whisper-server as <code>-m</code>
                  </p>
                </div>
              )}

              {/* Alias */}
              {showAlias && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">
                    Alias <span className="text-nord-11">*</span>
                  </label>
                  <input
                    type="text"
                    name="alias"
                    value={aliasValue ?? value.alias ?? ''}
                    onChange={(e) => {
                      if (onAliasChange) {
                        onAliasChange(e.target.value);
                      } else {
                        onChange({ ...value, alias: e.target.value });
                      }
                    }}
                    placeholder="whisper-tiny:3500"
                    required
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>
              )}

              {/* Model file selector — intents point at a directory, not a file */}
              {forIntent && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">
                    Model file {modelFileRequired && <span className="text-nord-11">*</span>}
                  </label>
                  <input
                    type="text"
                    name="model_file"
                    value={value.model_file || ''}
                    onChange={handleChange}
                    placeholder="ggml-tiny.bin"
                    required={modelFileRequired}
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent font-mono text-sm"
                  />
                  <p className="text-xs text-nord-4 mt-1">Which GGML file to serve inside the downloaded snapshot.</p>
                  {fieldError('backend.model_file')}
                </div>
              )}

              {/* Language */}
              <div>
                <label className="block text-sm font-medium text-nord-4 mb-1">Language</label>
                <input
                  type="text"
                  name="language"
                  value={value.language || ''}
                  onChange={handleChange}
                  placeholder="auto"
                  className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                />
                <p className="text-xs text-nord-4 mt-1">Spoken language, or auto to detect it</p>
              </div>

              {/* Threads */}
              <div>
                <label className="block text-sm font-medium text-nord-4 mb-1">Threads</label>
                <input
                  type="number"
                  name="threads"
                  value={value.threads ?? 4}
                  onChange={handleChange}
                  min="1"
                  className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                />
              </div>

              {/* Device */}
              <div>
                <label className="block text-sm font-medium text-nord-4 mb-1">Device</label>
                <select
                  name="device"
                  value={value.device || 'auto'}
                  onChange={handleChange}
                  className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                >
                  <option value="auto">auto (detect)</option>
                  <option value="cpu">cpu</option>
                </select>
                <p className="text-xs text-nord-4 mt-1">whisper.cpp runs on the CPU unless built with GPU support</p>
              </div>
            </>
          ) : primaryBackend === 'nemospeech' ? (
            /* NeMo-Speech.cpp specific fields */
            <>
              {/* Model Path */}
              {showModelFields && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">
                    Decoder GGUF <span className="text-nord-11">*</span>
                  </label>
                  <input
                    type="text"
                    name="model"
                    value={value.model || ''}
                    onChange={handleChange}
                    placeholder="/path/to/decoder.gguf"
                    required
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                  <p className="text-xs text-nord-4 mt-1">
                    Passed to nemo-speech as <code>--asr-model</code>
                  </p>
                </div>
              )}

              {/* Alias */}
              {showAlias && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">
                    Alias <span className="text-nord-11">*</span>
                  </label>
                  <input
                    type="text"
                    name="alias"
                    value={aliasValue ?? value.alias ?? ''}
                    onChange={(e) => {
                      if (onAliasChange) {
                        onAliasChange(e.target.value);
                      } else {
                        onChange({ ...value, alias: e.target.value });
                      }
                    }}
                    placeholder="nemotron-stream-en:3502"
                    required
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>
              )}

              {/* Model file selector — intents point at a directory, not a file */}
              {forIntent && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">
                    Decoder file {modelFileRequired && <span className="text-nord-11">*</span>}
                  </label>
                  <input
                    type="text"
                    name="model_file"
                    value={value.model_file || ''}
                    onChange={handleChange}
                    placeholder="*.q8_0.gguf"
                    required={modelFileRequired}
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent font-mono text-sm"
                  />
                  <p className="text-xs text-nord-4 mt-1">
                    Which GGUF to serve inside the downloaded snapshot. The decoder is required; the encoder is a
                    separate file.
                  </p>
                  {fieldError('backend.model_file')}
                </div>
              )}

              {/* Encoder sidecar */}
              <div>
                <label className="block text-sm font-medium text-nord-4 mb-1">Encoder (Optional)</label>
                <input
                  type="text"
                  name="encoder"
                  value={value.encoder || ''}
                  onChange={handleChange}
                  placeholder="encoder.gguf"
                  className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent font-mono text-sm"
                />
                <p className="text-xs text-nord-4 mt-1">Paired encoder GGUF, when the release ships one</p>
              </div>

              {/* Speaker diarizer */}
              <div>
                <label className="block text-sm font-medium text-nord-4 mb-1">Diarizer (Optional)</label>
                <input
                  type="text"
                  name="diar_model"
                  value={value.diar_model || ''}
                  onChange={handleChange}
                  placeholder="sortformer.gguf"
                  className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent font-mono text-sm"
                />
                <p className="text-xs text-nord-4 mt-1">
                  Required when diarization is on; without it only <code>diarized_json</code> is refused
                </p>
              </div>

              {/* Diarize */}
              <div className="flex items-center gap-2">
                <input
                  type="checkbox"
                  id={forIntent ? 'intent-nemo-diarize' : 'add-nemo-diarize'}
                  name="diarize"
                  checked={!!value.diarize}
                  onChange={handleChange}
                  className="w-4 h-4 rounded border-nord-3 bg-nord-2 text-nord-10 focus:ring-nord-10"
                />
                <label
                  htmlFor={forIntent ? 'intent-nemo-diarize' : 'add-nemo-diarize'}
                  className="text-sm font-medium text-nord-4"
                >
                  Speaker diarization
                </label>
              </div>

              {/* Language */}
              <div>
                <label className="block text-sm font-medium text-nord-4 mb-1">Language</label>
                <input
                  type="text"
                  name="language"
                  value={value.language || ''}
                  onChange={handleChange}
                  placeholder="en"
                  className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                />
              </div>

              {/* Instruction */}
              <div>
                <label className="block text-sm font-medium text-nord-4 mb-1">Instruction (Optional)</label>
                <input
                  type="text"
                  name="instruction"
                  value={value.instruction || ''}
                  onChange={handleChange}
                  placeholder="Transcribe verbatim."
                  className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                />
                <p className="text-xs text-nord-4 mt-1">
                  Style hint passed to nemo-speech as <code>--instruction</code>
                </p>
              </div>

              {/* Translate To */}
              <div>
                <label className="block text-sm font-medium text-nord-4 mb-1">Translate To (Optional)</label>
                <input
                  type="text"
                  name="translate_to"
                  value={value.translate_to || ''}
                  onChange={handleChange}
                  placeholder="hu"
                  className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                />
                <p className="text-xs text-nord-4 mt-1">
                  Target language passed to nemo-speech as <code>--translate-to</code>
                </p>
              </div>

              {/* Device */}
              <div>
                <label className="block text-sm font-medium text-nord-4 mb-1">Device</label>
                <select
                  name="device"
                  value={value.device || 'auto'}
                  onChange={handleChange}
                  className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                >
                  <option value="auto">auto (detect)</option>
                  <option value="cpu">cpu</option>
                  <option value="cuda">cuda</option>
                </select>
                <p className="text-xs text-nord-4 mt-1">nemo-speech is built per backend; cpu always works</p>
              </div>
            </>
          ) : (
            /* HuggingFace specific fields */
            <>
              {/* Model ID */}
              {showModelFields && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">
                    Model ID <span className="text-nord-11">*</span>
                  </label>
                  <input
                    type="text"
                    name="model_id"
                    value={value.model_id || ''}
                    onChange={handleChange}
                    placeholder="microsoft/deberta-v3-base or /local/path"
                    required
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                  <p className="text-xs text-nord-4 mt-1">HuggingFace model ID or local path</p>
                </div>
              )}

              {/* Alias */}
              {showAlias && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">
                    Alias <span className="text-nord-11">*</span>
                  </label>
                  <input
                    type="text"
                    name="alias"
                    value={aliasValue ?? value.alias ?? ''}
                    onChange={(e) => {
                      if (onAliasChange) {
                        onAliasChange(e.target.value);
                      } else {
                        onChange({ ...value, alias: e.target.value });
                      }
                    }}
                    placeholder="classifier:deberta"
                    required
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>
              )}

              {/* Device */}
              <div>
                <label className="block text-sm font-medium text-nord-4 mb-1">Device</label>
                <select
                  name="device"
                  value={value.device || 'auto'}
                  onChange={handleChange}
                  className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                >
                  {DEVICE_OPTIONS.map((d) => (
                    <option key={d} value={d}>
                      {d === 'auto' ? 'auto (detect)' : d}
                    </option>
                  ))}
                </select>
                {fieldError('backend.device')}
              </div>

              {/* Dtype */}
              <div>
                <label className="block text-sm font-medium text-nord-4 mb-1">Data Type</label>
                <select
                  name="dtype"
                  value={value.dtype || 'auto'}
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

              {/* Max Length — audio models chunk instead of truncating, decision models have none */}
              {huggingFaceMode !== 'audio' && huggingFaceMode !== 'decision' && (
                <div key="max-length">
                  <label className="block text-sm font-medium text-nord-4 mb-1">Max Length</label>
                  <input
                    type="number"
                    name="max_length"
                    value={value.max_length}
                    onChange={handleChange}
                    min="1"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                </div>
              )}

              {/* Decision-specific: optional decision.json override */}
              {huggingFaceMode === 'decision' && (
                <div key="decision-config" className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">Decision config (Optional)</label>
                  <input
                    type="text"
                    name="decision_config"
                    value={value.decision_config || ''}
                    onChange={handleChange}
                    placeholder="decision.json or /path/to/decision.json"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent font-mono text-sm"
                  />
                  <p className="text-xs text-nord-4 mt-1">
                    Optional path passed as <code>--decision-config</code>. A relative name resolves only inside a local
                    model directory, so a HuggingFace repo id needs an absolute path. When unset the model repo&apos;s
                    own <code>decision.json</code> / <code>decision_template.jinja</code> is used.
                  </p>
                  {fieldError('backend.decision_config')}
                </div>
              )}

              {/* Audio-specific: chunking, language, file filters */}
              {huggingFaceMode === 'audio' && (
                <>
                  <div>
                    <label className="block text-sm font-medium text-nord-4 mb-1">Chunk Length (s)</label>
                    <input
                      type="number"
                      name="chunk_length_s"
                      value={value.chunk_length_s ?? 30}
                      onChange={handleChange}
                      min="1"
                      step="0.5"
                      className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                    />
                    <p className="text-xs text-nord-4 mt-1">
                      Window for long-form audio; 30 s is what Whisper was trained on
                    </p>
                  </div>

                  <div>
                    <label className="block text-sm font-medium text-nord-4 mb-1">Batch Size</label>
                    <input
                      type="number"
                      name="batch_size"
                      value={value.batch_size ?? 8}
                      onChange={handleChange}
                      min="1"
                      className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                    />
                  </div>

                  <div>
                    <label className="block text-sm font-medium text-nord-4 mb-1">Language</label>
                    <input
                      type="text"
                      name="language"
                      value={value.language || ''}
                      onChange={handleChange}
                      placeholder="hu"
                      className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                    />
                    <p className="text-xs text-nord-4 mt-1">Spoken language; empty lets the checkpoint decide</p>
                  </div>
                </>
              )}

              {/* Classification-specific: Labels */}
              {huggingFaceMode === 'classifier' && (
                <div className="md:col-span-2">
                  <label className="block text-sm font-medium text-nord-4 mb-1">Labels (Optional)</label>
                  <input
                    type="text"
                    value={labelsInput}
                    onChange={(e) => {
                      setLabelsInput(e.target.value);
                      onChange({
                        ...value,
                        labels: e.target.value
                          .split(',')
                          .map((l) => l.trim())
                          .filter((l) => l),
                      });
                    }}
                    placeholder="positive, negative, neutral"
                    className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:ring-2 focus:ring-nord-10 focus:border-transparent"
                  />
                  <p className="text-xs text-nord-4 mt-1">
                    Comma-separated list of label names. Leave empty to use model defaults.
                  </p>
                </div>
              )}

              {/* Embedding-specific: Normalize Embeddings */}
              {huggingFaceMode === 'embedding' && (
                <div className="flex items-start gap-3">
                  <input
                    type="checkbox"
                    id="normalize_embeddings"
                    name="normalize_embeddings"
                    checked={!!value.normalize_embeddings}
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
                  checked={!!value.trust_remote_code}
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
              {huggingFaceMode === 'causal' && (
                <div className="flex items-start gap-3">
                  <input
                    type="checkbox"
                    id="use_flash_attention"
                    name="use_flash_attention"
                    checked={!!value.use_flash_attention}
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
      </div>
    </div>
  );
}
