/**
 * Decision models across the WebUI: the llama.cpp decision mode and the
 * HuggingFace decision backend, their defaults, categories and form sections.
 */

import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AddInstanceModal } from '@/components/AddInstanceModal';
import { BackendConfigFields } from '@/components/BackendConfigFields';
import { EditInstanceModal } from '@/components/EditInstanceModal';
import { HostCard } from '@/components/HostCard';
import { InstanceCard } from '@/components/InstanceCard';
import { IntentFormModal } from '@/components/IntentFormModal';
import { UnifiedTable } from '@/components/UnifiedTable';
import solarClient from '@/api/client';
import {
  getBackendColor,
  getBackendLabel,
  getFullModelColor,
  getFullModelHexColor,
  getFullModelLabel,
  getModelCategory,
  Instance,
  InstanceConfig,
  isHuggingFaceDecisionConfig,
} from '@/api/types';
import {
  HUGGINGFACE_MODES,
  LLAMACPP_MODES,
  getBackendTypeFromSelection,
  getDefaultConfig,
  stripEmptyOptionalFields,
} from '@/lib/backendConfig';

const noop = vi.fn().mockResolvedValue(undefined);

function instance(id: string, config: InstanceConfig): Instance {
  return {
    id,
    config,
    status: 'running',
    created_at: '2026-01-01T00:00:00Z',
    retry_count: 0,
  };
}

function hfDecisionConfig(overrides: Record<string, unknown> = {}): InstanceConfig {
  return {
    ...getDefaultConfig('huggingface', 'decision'),
    model_id: 'org/decision-model',
    alias: 'decision:demo',
    decision_config: 'decision.json',
    ...overrides,
  } as InstanceConfig;
}

function llamaDecisionConfig(overrides: Record<string, unknown> = {}): InstanceConfig {
  return {
    ...getDefaultConfig('llamacpp', 'decision'),
    model: '/models/decision.gguf',
    alias: 'decision:gguf',
    mmproj: 'mmproj.gguf',
    ...overrides,
  } as InstanceConfig;
}

const GENERATION_ONLY_FIELDS = {
  special: true,
  chat_template_file: '/tmp/template.jinja',
  chat_template_kwargs: '{"enable_thinking":true}',
  reasoning: 'on',
  reasoning_budget: 512,
};

const decisionMode = () => screen.getByRole('button', { name: /Decision/ });
const huggingFaceButton = () => screen.getByRole('button', { name: /HuggingFace/ });

describe('decision modes, mappings and defaults', () => {
  it('offers Decision in both backend mode lists', () => {
    expect(LLAMACPP_MODES.map((option) => option.value)).toContain('decision');
    expect(HUGGINGFACE_MODES.map((option) => option.value)).toContain('decision');
  });

  it('maps the HuggingFace decision mode to its backend type', () => {
    expect(getBackendTypeFromSelection('huggingface', 'decision')).toBe('huggingface_decision');
  });

  it('gives a HuggingFace decision instance the decision defaults', () => {
    const config = getDefaultConfig('huggingface', 'decision');

    expect(config).toMatchObject({
      backend_type: 'huggingface_decision',
      model_id: '',
      alias: '',
      device: 'auto',
      dtype: 'auto',
      trust_remote_code: false,
      decision_config: '',
    });
    expect(config.max_length).toBeUndefined();
  });

  it('drops server-derived fields for a HuggingFace decision intent', () => {
    const config = getDefaultConfig('huggingface', 'decision', true);

    expect(config.backend_type).toBe('huggingface_decision');
    expect(config.model_id).toBeUndefined();
    expect(config.alias).toBeUndefined();
    expect(config.file_filters).toEqual([]);
    expect(config.decision_config).toBe('');
  });

  it('strips an empty decision_config and keeps a real one', () => {
    expect(stripEmptyOptionalFields({ backend_type: 'huggingface_decision', decision_config: '' })).toEqual({
      backend_type: 'huggingface_decision',
    });
    expect(
      stripEmptyOptionalFields({ backend_type: 'huggingface_decision', decision_config: 'decision.json' })
        .decision_config,
    ).toBe('decision.json');
  });

  it('strips generation-only llama.cpp fields from a decision config', () => {
    expect(
      stripEmptyOptionalFields({
        backend_type: 'llamacpp',
        model_type: 'decision',
        mmproj: 'mmproj.gguf',
        special: true,
        chat_template_file: '/tmp/template.jinja',
        chat_template_kwargs: '{"enable_thinking":true}',
        reasoning: 'on',
        reasoning_budget: 512,
        spec_type: 'draft-dspark',
        spec_draft_model: '*DSpark*.gguf',
      }),
    ).toEqual({ backend_type: 'llamacpp', model_type: 'decision', mmproj: 'mmproj.gguf' });
  });

  it('keeps generation-only llama.cpp fields on embedding and reranker configs', () => {
    // llama-server accepts --special, --chat-template-* and --reasoning for
    // any model type and the host passes them through, so only a decision
    // config (whose form hides them) drops them.
    for (const model_type of ['embedding', 'reranker']) {
      const config = {
        backend_type: 'llamacpp',
        model_type,
        model: '/models/llama.gguf',
        special: true,
        chat_template_file: '/tmp/template.jinja',
        chat_template_kwargs: '{"enable_thinking":true}',
        reasoning: 'on',
        reasoning_budget: 512,
      };
      expect(stripEmptyOptionalFields(config)).toEqual(config);
    }
  });

  it('strips pooling outside embedding and mmproj outside vision-capable types', () => {
    expect(
      stripEmptyOptionalFields({
        backend_type: 'llamacpp',
        model_type: 'decision',
        pooling: 'mean',
        mmproj: 'mmproj.gguf',
        mmproj_offload: false,
      }),
    ).toEqual({
      backend_type: 'llamacpp',
      model_type: 'decision',
      mmproj: 'mmproj.gguf',
      mmproj_offload: false,
    });
    expect(
      stripEmptyOptionalFields({
        backend_type: 'llamacpp',
        model_type: 'embedding',
        pooling: 'mean',
        mmproj: 'mmproj.gguf',
        mmproj_offload: false,
      }),
    ).toEqual({ backend_type: 'llamacpp', model_type: 'embedding', pooling: 'mean' });
    expect(
      stripEmptyOptionalFields({
        backend_type: 'llamacpp',
        model_type: 'reranker',
        pooling: 'mean',
        mmproj: 'mmproj.gguf',
        mmproj_offload: false,
      }),
    ).toEqual({ backend_type: 'llamacpp', model_type: 'reranker' });
  });
});

describe('decision labels, colours and categories', () => {
  it('labels the HuggingFace decision backend', () => {
    expect(getBackendLabel('huggingface_decision')).toBe('HF Decision');
    expect(getBackendColor('huggingface_decision')).toBe('bg-nord-6 text-nord-0');
  });

  it('puts both decision modes in the decision category', () => {
    expect(getModelCategory(hfDecisionConfig())).toBe('decision');
    expect(getModelCategory(llamaDecisionConfig())).toBe('decision');
  });

  it('gives both decision modes a full label, colour and hex colour', () => {
    const configs = [hfDecisionConfig(), llamaDecisionConfig()];

    for (const config of configs) {
      expect(getFullModelColor(config)).toBe('bg-nord-6 text-nord-0');
      expect(getFullModelHexColor(config)).toBe('#ECEFF4');
    }
    expect(getFullModelLabel(hfDecisionConfig())).toBe('HF Decision');
    expect(getFullModelLabel(llamaDecisionConfig())).toBe('llama.cpp Decision');
  });

  it('recognises only the HuggingFace decision config', () => {
    expect(isHuggingFaceDecisionConfig(hfDecisionConfig())).toBe(true);
    expect(isHuggingFaceDecisionConfig(llamaDecisionConfig())).toBe(false);
  });
});

describe('BackendConfigFields decision surfaces', () => {
  it('offers Decision as a llama.cpp mode and switches to its defaults', async () => {
    const onChange = vi.fn();
    render(<BackendConfigFields value={{ backend_type: 'llamacpp' }} onChange={onChange} forIntent />);

    expect(decisionMode()).toBeInTheDocument();
    await userEvent.click(decisionMode());

    expect(onChange).toHaveBeenCalledWith(
      expect.objectContaining({ backend_type: 'llamacpp', model_type: 'decision', mmproj: '' }),
    );
  });

  it('renders the llama.cpp decision projector field and hides LLM-only fields', () => {
    render(
      <BackendConfigFields
        value={{ backend_type: 'llamacpp', model_type: 'decision', mmproj: 'mmproj.gguf' }}
        onChange={vi.fn()}
        forIntent
      />,
    );

    expect(screen.getByPlaceholderText('mmproj-BF16.gguf')).toHaveValue('mmproj.gguf');
    expect(screen.getByText('Projector GPU Offload')).toBeInTheDocument();
    expect(screen.queryByLabelText('Speculative decoding')).not.toBeInTheDocument();
    expect(screen.queryByText('Chat Template Kwargs (Optional)')).not.toBeInTheDocument();
  });

  it('offers Decision as a HuggingFace mode and switches to its defaults', async () => {
    const onChange = vi.fn();
    render(<BackendConfigFields value={{ backend_type: 'huggingface_causal' }} onChange={onChange} forIntent />);

    await userEvent.click(decisionMode());

    expect(onChange).toHaveBeenCalledWith(
      expect.objectContaining({
        backend_type: 'huggingface_decision',
        device: 'auto',
        dtype: 'auto',
        trust_remote_code: false,
        decision_config: '',
      }),
    );
  });

  it('renders the decision config section and hides max length', () => {
    render(
      <BackendConfigFields
        value={{ backend_type: 'huggingface_decision', decision_config: 'decision.json' }}
        onChange={vi.fn()}
        forIntent
      />,
    );

    expect(screen.getByText('Decision config (Optional)')).toBeInTheDocument();
    expect(screen.getByPlaceholderText('decision.json or /path/to/decision.json')).toHaveValue('decision.json');
    expect(screen.getByText(/resolves only inside a local model directory/)).toBeInTheDocument();
    expect(screen.queryByText('Max Length')).not.toBeInTheDocument();
    expect(screen.getByText('Trust Remote Code')).toBeInTheDocument();
  });

  it('selects the decision modes from an existing stored config', () => {
    render(
      <BackendConfigFields
        value={{ backend_type: 'llamacpp', model_type: 'decision', mmproj: 'mmproj.gguf' }}
        onChange={vi.fn()}
        forIntent
      />,
    );

    expect(decisionMode()).toBeInTheDocument();
    expect(screen.getByPlaceholderText('mmproj-BF16.gguf')).toBeInTheDocument();
    expect(screen.queryByText('Chat Template Kwargs (Optional)')).not.toBeInTheDocument();
    expect(screen.queryByLabelText('Speculative decoding')).not.toBeInTheDocument();
  });
});

describe('AddInstanceModal decision forms', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('creates a HuggingFace decision instance with its decision config', async () => {
    const onCreate = vi.fn().mockResolvedValue(undefined);
    render(<AddInstanceModal hostId="h1" hostName="host" onClose={vi.fn()} onCreate={onCreate} />);

    await userEvent.click(huggingFaceButton());
    await userEvent.click(decisionMode());
    expect(screen.getByRole('button', { name: /Create HF Decision Instance/ })).toBeInTheDocument();

    await userEvent.type(screen.getByPlaceholderText('microsoft/deberta-v3-base or /local/path'), 'org/decision-model');
    await userEvent.type(screen.getByPlaceholderText('classifier:deberta'), 'decision:demo');
    await userEvent.type(screen.getByPlaceholderText('decision.json or /path/to/decision.json'), 'decision.json');
    await userEvent.click(screen.getByRole('button', { name: /Create HF Decision Instance/ }));

    await waitFor(() => expect(onCreate).toHaveBeenCalledTimes(1));
    expect(onCreate).toHaveBeenCalledWith(
      'h1',
      expect.objectContaining({
        backend_type: 'huggingface_decision',
        model_id: 'org/decision-model',
        alias: 'decision:demo',
        device: 'auto',
        dtype: 'auto',
        trust_remote_code: false,
        decision_config: 'decision.json',
      }),
    );
    expect(onCreate.mock.calls[0][1]).not.toHaveProperty('max_length');
  });

  it('keeps HuggingFace model id and alias when switching modes in AddInstanceModal', async () => {
    render(<AddInstanceModal hostId="h1" hostName="host" onClose={vi.fn()} onCreate={vi.fn()} />);

    await userEvent.click(huggingFaceButton());
    await userEvent.type(screen.getByPlaceholderText('microsoft/deberta-v3-base or /local/path'), 'org/demo');
    await userEvent.type(screen.getByPlaceholderText('classifier:deberta'), 'demo:1');
    await userEvent.click(decisionMode());

    expect(screen.getByPlaceholderText('microsoft/deberta-v3-base or /local/path')).toHaveValue('org/demo');
    expect(screen.getByPlaceholderText('classifier:deberta')).toHaveValue('demo:1');
  });

  it('keeps the llama.cpp model path and alias when switching modes in AddInstanceModal', async () => {
    render(<AddInstanceModal hostId="h1" hostName="host" onClose={vi.fn()} onCreate={vi.fn()} />);

    await userEvent.type(screen.getByPlaceholderText('/path/to/model.gguf'), '/models/demo.gguf');
    await userEvent.type(screen.getByPlaceholderText('model-name:size'), 'demo:1');
    await userEvent.click(screen.getByRole('button', { name: /Embedding/ }));

    expect(screen.getByPlaceholderText('/path/to/model.gguf')).toHaveValue('/models/demo.gguf');
    expect(screen.getByPlaceholderText('model-name:size')).toHaveValue('demo:1');
  });

  it('creates a llama.cpp decision instance with its mmproj', async () => {
    const onCreate = vi.fn().mockResolvedValue(undefined);
    render(<AddInstanceModal hostId="h1" hostName="host" onClose={vi.fn()} onCreate={onCreate} />);

    await userEvent.click(decisionMode());
    await userEvent.type(screen.getByPlaceholderText('/path/to/model.gguf'), '/models/decision.gguf');
    await userEvent.type(screen.getByPlaceholderText('/path/to/mmproj.gguf'), '/models/mmproj.gguf');
    await userEvent.type(screen.getByPlaceholderText('model-name:size'), 'decision:gguf');
    await userEvent.click(screen.getByRole('button', { name: /Create llama\.cpp Instance/ }));

    await waitFor(() => expect(onCreate).toHaveBeenCalledTimes(1));
    expect(onCreate).toHaveBeenCalledWith(
      'h1',
      expect.objectContaining({
        backend_type: 'llamacpp',
        model_type: 'decision',
        model: '/models/decision.gguf',
        mmproj: '/models/mmproj.gguf',
        alias: 'decision:gguf',
      }),
    );
  });
});

describe('EditInstanceModal decision forms', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('hydrates and submits a HuggingFace decision config', async () => {
    const onUpdate = vi.fn().mockResolvedValue(undefined);
    render(
      <EditInstanceModal
        instance={instance('d1', hfDecisionConfig())}
        hostId="h1"
        onClose={vi.fn()}
        onUpdate={onUpdate}
      />,
    );

    expect(screen.queryByText('Max Length')).not.toBeInTheDocument();
    // A relative decision_config resolves inside a local model directory only.
    expect(screen.getByText(/resolves only inside a local model directory/)).toBeInTheDocument();
    const decisionConfigInput = screen.getByDisplayValue('decision.json');
    await userEvent.clear(decisionConfigInput);
    await userEvent.type(decisionConfigInput, 'custom-decision.json');
    await userEvent.click(screen.getByRole('button', { name: /Save Changes/ }));

    await waitFor(() => expect(onUpdate).toHaveBeenCalledTimes(1));
    expect(onUpdate).toHaveBeenCalledWith(
      'h1',
      'd1',
      expect.objectContaining({
        backend_type: 'huggingface_decision',
        model_id: 'org/decision-model',
        alias: 'decision:demo',
        decision_config: 'custom-decision.json',
      }),
    );
  });

  it('strips a cleared decision_config on edit', async () => {
    const onUpdate = vi.fn().mockResolvedValue(undefined);
    render(
      <EditInstanceModal
        instance={instance('d1', hfDecisionConfig())}
        hostId="h1"
        onClose={vi.fn()}
        onUpdate={onUpdate}
      />,
    );

    await userEvent.clear(screen.getByDisplayValue('decision.json'));
    await userEvent.click(screen.getByRole('button', { name: /Save Changes/ }));

    await waitFor(() => expect(onUpdate).toHaveBeenCalledTimes(1));
    const config = onUpdate.mock.calls[0][2];
    expect(config.backend_type).toBe('huggingface_decision');
    expect(config).not.toHaveProperty('decision_config');
  });

  it('hydrates and submits a llama.cpp decision config', async () => {
    const onUpdate = vi.fn().mockResolvedValue(undefined);
    render(
      <EditInstanceModal
        instance={instance(
          'd2',
          llamaDecisionConfig({
            chat_template_file: '/tmp/template.jinja',
            chat_template_kwargs: '{"enable_thinking":true}',
            reasoning: 'on',
            reasoning_budget: 512,
            special: true,
          }),
        )}
        hostId="h1"
        onClose={vi.fn()}
        onUpdate={onUpdate}
      />,
    );

    expect(screen.getByRole('option', { name: 'Decision' })).toBeInTheDocument();
    expect(screen.getByPlaceholderText('/path/to/mmproj.gguf')).toHaveValue('mmproj.gguf');
    expect(screen.getByText(/image-capable decision models/)).toBeInTheDocument();
    expect(screen.queryByText('Chat Template Kwargs (Optional)')).not.toBeInTheDocument();
    expect(screen.queryByText('Enable --special flag')).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /Save Changes/ }));

    await waitFor(() => expect(onUpdate).toHaveBeenCalledTimes(1));
    expect(onUpdate).toHaveBeenCalledWith(
      'h1',
      'd2',
      expect.objectContaining({
        backend_type: 'llamacpp',
        model_type: 'decision',
        model: '/models/decision.gguf',
        mmproj: 'mmproj.gguf',
        alias: 'decision:gguf',
      }),
    );
    const config = onUpdate.mock.calls[0][2];
    for (const field of ['chat_template_file', 'chat_template_kwargs', 'reasoning', 'reasoning_budget', 'special']) {
      expect(config).not.toHaveProperty(field);
    }
  });

  it('hides LLM-only fields when switching a llama.cpp instance to decision and drops stale values', async () => {
    const onUpdate = vi.fn().mockResolvedValue(undefined);
    render(
      <EditInstanceModal
        instance={instance(
          'd3',
          llamaDecisionConfig({
            model_type: 'llm',
            model: '/models/llm.gguf',
            alias: 'llm:draft',
            chat_template_file: '/tmp/template.jinja',
            chat_template_kwargs: '{"enable_thinking":true}',
            reasoning: 'on',
            reasoning_budget: 512,
            special: true,
            mmproj: '',
          }),
        )}
        hostId="h1"
        onClose={vi.fn()}
        onUpdate={onUpdate}
      />,
    );

    expect(screen.getByText('Chat Template Kwargs (Optional)')).toBeInTheDocument();
    const modelTypeSelect = document.querySelector('select[name="model_type"]') as HTMLSelectElement;
    await userEvent.selectOptions(modelTypeSelect, 'decision');

    expect(screen.queryByText('Chat Template Kwargs (Optional)')).not.toBeInTheDocument();
    expect(screen.queryByText('Enable --special flag')).not.toBeInTheDocument();

    await userEvent.selectOptions(modelTypeSelect, 'llm');
    expect(screen.getByText('Chat Template Kwargs (Optional)')).toBeInTheDocument();
    expect(screen.getByPlaceholderText('{"enable_thinking":true}')).toHaveValue('');
    expect(screen.getByLabelText(/Enable --special flag/)).not.toBeChecked();
    await userEvent.selectOptions(modelTypeSelect, 'decision');
    await userEvent.click(screen.getByRole('button', { name: /Save Changes/ }));

    await waitFor(() => expect(onUpdate).toHaveBeenCalledTimes(1));
    const config = onUpdate.mock.calls[0][2];
    expect(config.model_type).toBe('decision');
    for (const field of ['chat_template_file', 'chat_template_kwargs', 'reasoning', 'reasoning_budget', 'special']) {
      expect(config).not.toHaveProperty(field);
    }
  });

  it('keeps the generation-only fields on a pre-existing embedding instance', async () => {
    const onUpdate = vi.fn().mockResolvedValue(undefined);
    render(
      <EditInstanceModal
        instance={instance('e1', {
          ...getDefaultConfig('llamacpp', 'embedding'),
          model: '/models/embed.gguf',
          alias: 'embed:demo',
          pooling: 'mean',
          ...GENERATION_ONLY_FIELDS,
        } as InstanceConfig)}
        hostId="h1"
        onClose={vi.fn()}
        onUpdate={onUpdate}
      />,
    );

    expect(screen.getByText('Chat Template File (Optional)')).toBeInTheDocument();
    expect(screen.getByText('Chat Template Kwargs (Optional)')).toBeInTheDocument();
    expect(screen.getByText('Reasoning (Optional)')).toBeInTheDocument();
    expect(screen.getByText('Reasoning Budget (Optional)')).toBeInTheDocument();
    expect(screen.getByLabelText(/Enable --special flag/)).toBeChecked();
    await userEvent.click(screen.getByRole('button', { name: /Save Changes/ }));

    await waitFor(() => expect(onUpdate).toHaveBeenCalledTimes(1));
    expect(onUpdate).toHaveBeenCalledWith(
      'h1',
      'e1',
      expect.objectContaining({
        backend_type: 'llamacpp',
        model_type: 'embedding',
        pooling: 'mean',
        ...GENERATION_ONLY_FIELDS,
      }),
    );
  });

  it('does not drop the generation-only fields when switching to reranker', async () => {
    const onUpdate = vi.fn().mockResolvedValue(undefined);
    render(
      <EditInstanceModal
        instance={instance('e2', {
          ...getDefaultConfig('llamacpp', 'embedding'),
          model: '/models/llama.gguf',
          alias: 'llama:draft',
          ...GENERATION_ONLY_FIELDS,
        } as InstanceConfig)}
        hostId="h1"
        onClose={vi.fn()}
        onUpdate={onUpdate}
      />,
    );

    const modelTypeSelect = document.querySelector('select[name="model_type"]') as HTMLSelectElement;
    await userEvent.selectOptions(modelTypeSelect, 'reranker');

    expect(screen.getByText('Chat Template Kwargs (Optional)')).toBeInTheDocument();
    expect(screen.getByLabelText(/Enable --special flag/)).toBeChecked();
    await userEvent.click(screen.getByRole('button', { name: /Save Changes/ }));

    await waitFor(() => expect(onUpdate).toHaveBeenCalledTimes(1));
    const config = onUpdate.mock.calls[0][2];
    expect(config).toMatchObject({ model_type: 'reranker', ...GENERATION_ONLY_FIELDS });
  });

  it('clears stale pooling when leaving embedding for decision', async () => {
    const onUpdate = vi.fn().mockResolvedValue(undefined);
    render(
      <EditInstanceModal
        instance={instance(
          'd4',
          llamaDecisionConfig({
            model_type: 'embedding',
            pooling: 'mean',
            mmproj: 'mmproj.gguf',
            mmproj_offload: false,
          }),
        )}
        hostId="h1"
        onClose={vi.fn()}
        onUpdate={onUpdate}
      />,
    );

    const modelTypeSelect = document.querySelector('select[name="model_type"]') as HTMLSelectElement;
    await userEvent.selectOptions(modelTypeSelect, 'decision');
    await userEvent.click(screen.getByRole('button', { name: /Save Changes/ }));

    await waitFor(() => expect(onUpdate).toHaveBeenCalledTimes(1));
    const config = onUpdate.mock.calls[0][2];
    expect(config.model_type).toBe('decision');
    expect(config).not.toHaveProperty('pooling');
    expect(config.mmproj).toBe('mmproj.gguf');
  });

  it('clears mmproj when switching from decision to embedding or reranker', async () => {
    const onUpdate = vi.fn().mockResolvedValue(undefined);
    render(
      <EditInstanceModal
        instance={instance(
          'd5',
          llamaDecisionConfig({
            model_type: 'decision',
            mmproj: 'mmproj.gguf',
            mmproj_offload: false,
          }),
        )}
        hostId="h1"
        onClose={vi.fn()}
        onUpdate={onUpdate}
      />,
    );

    const modelTypeSelect = document.querySelector('select[name="model_type"]') as HTMLSelectElement;
    await userEvent.selectOptions(modelTypeSelect, 'reranker');
    await userEvent.click(screen.getByRole('button', { name: /Save Changes/ }));

    await waitFor(() => expect(onUpdate).toHaveBeenCalledTimes(1));
    const config = onUpdate.mock.calls[0][2];
    expect(config.model_type).toBe('reranker');
    expect(config).not.toHaveProperty('mmproj');
    expect(config).not.toHaveProperty('mmproj_offload');
  });
});

describe('decision instance cards and tables', () => {
  it('shows the HuggingFace decision badge, model and decision config', () => {
    render(
      <InstanceCard
        instance={instance('d1', hfDecisionConfig())}
        hostId="h1"
        onStart={noop}
        onStop={noop}
        onRestart={noop}
        onUpdate={noop}
        onDelete={noop}
      />,
    );

    expect(screen.getByTitle('org/decision-model')).toBeInTheDocument();
    expect(screen.getByText('HF Decision')).toBeInTheDocument();
    expect(screen.getByText('Device:')).toBeInTheDocument();
    expect(screen.getByText('Dtype:')).toBeInTheDocument();
    expect(screen.getByText('Decision config:')).toBeInTheDocument();
    expect(screen.getByTitle('decision.json')).toBeInTheDocument();
  });

  it('shows the llama.cpp decision badge and model', () => {
    render(
      <InstanceCard
        instance={instance('d2', llamaDecisionConfig())}
        hostId="h1"
        onStart={noop}
        onStop={noop}
        onRestart={noop}
        onUpdate={noop}
        onDelete={noop}
      />,
    );

    expect(screen.getByTitle('/models/decision.gguf')).toBeInTheDocument();
    expect(screen.getByText('llama.cpp Decision')).toBeInTheDocument();
  });

  it('renders decision models in the unified table', () => {
    render(
      <UnifiedTable
        hosts={[
          {
            id: 'h1',
            name: 'host',
            instances: [instance('d1', hfDecisionConfig()), instance('d2', llamaDecisionConfig())],
          },
        ]}
        isHostReachable={() => true}
        onStartInstance={noop}
        onStopInstance={noop}
        onRestartInstance={noop}
        onUpdateInstance={noop}
        onDeleteInstance={noop}
      />,
    );

    expect(screen.getByTitle('org/decision-model')).toBeInTheDocument();
    expect(screen.getByTitle('/models/decision.gguf')).toBeInTheDocument();
    expect(screen.getByText('HF Decision')).toBeInTheDocument();
    expect(screen.getByText('llama.cpp Decision')).toBeInTheDocument();
  });

  it('counts a decision instance in the host card category strip', () => {
    render(
      <HostCard
        host={{
          id: 'h1',
          name: 'host',
          url: 'http://host:8001',
          api_key: 'key',
          status: 'online',
          instances: [instance('d1', hfDecisionConfig())],
        }}
        hostReachable
        onReorderInstance={vi.fn()}
        onStartInstance={noop}
        onStopInstance={noop}
        onRestartInstance={noop}
        onUpdateInstance={noop}
        onDeleteInstance={noop}
        onCreateInstance={noop}
        onDeleteHost={vi.fn()}
      />,
    );

    expect(screen.getByTitle('Decision: 1/1')).toBeInTheDocument();
  });
});

describe('IntentFormModal decision submission', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('submits a HuggingFace decision intent with its decision config', async () => {
    vi.spyOn(solarClient, 'getHosts').mockResolvedValue([]);
    const createIntent = vi.spyOn(solarClient, 'createIntent').mockResolvedValue({ id: 'intent-1' } as never);
    render(
      <IntentFormModal
        initial={{ alias: 'decision:demo', model_source: 'huggingface://org/decision-model' }}
        onClose={vi.fn()}
        onSaved={vi.fn()}
      />,
    );

    await userEvent.click(huggingFaceButton());
    await userEvent.click(decisionMode());
    await userEvent.type(screen.getByPlaceholderText('decision.json or /path/to/decision.json'), 'decision.json');
    await userEvent.click(screen.getByRole('button', { name: 'Submit Intent' }));

    await waitFor(() => expect(createIntent).toHaveBeenCalledTimes(1));
    const payload = createIntent.mock.calls[0][0];
    expect(payload).toMatchObject({
      alias: 'decision:demo',
      model_source: 'huggingface://org/decision-model',
      backend: {
        backend_type: 'huggingface_decision',
        device: 'auto',
        dtype: 'auto',
        trust_remote_code: false,
        decision_config: 'decision.json',
      },
    });
    expect(payload.backend).not.toHaveProperty('model_id');
    expect(payload.backend).not.toHaveProperty('alias');
    expect(payload.backend).not.toHaveProperty('host');
  });

  it('hydrates and clears decision_config when updating an existing decision intent', async () => {
    vi.spyOn(solarClient, 'getHosts').mockResolvedValue([]);
    const updateIntent = vi.spyOn(solarClient, 'updateIntent').mockResolvedValue({ id: 'intent-1' } as never);
    render(
      <IntentFormModal
        intent={
          {
            id: 'intent-1',
            alias: 'decision:demo',
            model_source: 'huggingface://org/decision-model',
            replicas: 1,
            priority: 'production',
            strategy: 'rolling',
            backend: {
              backend_type: 'huggingface_decision',
              device: 'cuda',
              dtype: 'float16',
              trust_remote_code: true,
              decision_config: 'decision.json',
            },
            placement: { roles: ['inference'], host_allow: [], host_deny: [] },
            resources: {},
            metadata: {},
            status: {
              phase: 'ready',
              reconcile: 'idle',
              desired_replicas: 1,
              observed_replicas: 1,
              ready_replicas: 1,
              updated_replicas: 1,
              available: true,
              shortfall: 0,
              replica_set: [],
              conditions: [],
              strategy_progress: null,
              last_error: null,
            },
          } as never
        }
        onClose={vi.fn()}
        onSaved={vi.fn()}
      />,
    );

    const input = screen.getByDisplayValue('decision.json');
    expect(screen.queryByText('Max Length')).not.toBeInTheDocument();
    await userEvent.clear(input);
    await userEvent.click(screen.getByRole('button', { name: 'Save changes' }));

    await waitFor(() => expect(updateIntent).toHaveBeenCalledTimes(1));
    const [id, payload] = updateIntent.mock.calls[0];
    expect(id).toBe('intent-1');
    expect(payload.backend).toMatchObject({ backend_type: 'huggingface_decision' });
    expect(payload.backend).not.toHaveProperty('decision_config');
  });
});
