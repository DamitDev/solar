import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import solarClient from '@/api/client';
import type { ApiEndpoint, ApiKey, ConcurrencyGroup } from '@/api/types';
import { ApiKeyFormModal } from '@/components/endpoints/ApiKeyFormModal';

vi.mock('@/api/client', () => ({
  default: {
    getConcurrencyGroups: vi.fn(),
    getConcurrencyLoad: vi.fn(),
    previewEndpointModels: vi.fn(),
    createApiKey: vi.fn(),
    updateApiKey: vi.fn(),
    rotateApiKey: vi.fn(),
  },
}));

const mockedClient = vi.mocked(solarClient);

const endpoint = (overrides: Partial<ApiEndpoint> = {}): ApiEndpoint => ({
  id: 'ep-1',
  name: 'Primary',
  description: null,
  serve_all_models: true,
  model_patterns: [],
  key_count: 0,
  created_at: '2026-08-01T00:00:00Z',
  updated_at: '2026-08-01T00:00:00Z',
  ...overrides,
});

const concurrencyGroup = (overrides: Partial<ConcurrencyGroup> = {}): ConcurrencyGroup => ({
  id: 'group-a',
  name: 'team-alpha',
  limits: { core: 2 },
  created_at: '2026-08-01T00:00:00Z',
  updated_at: '2026-08-01T00:00:00Z',
  ...overrides,
});

const apiKey = (overrides: Partial<ApiKey> = {}): ApiKey => ({
  id: 'key-1',
  endpoint_id: 'ep-1',
  name: 'CI runner',
  key: 'sk-test-key',
  description: null,
  enabled: true,
  last_used_at: null,
  concurrency_group_id: null,
  concurrency_overrides: {},
  created_at: '2026-08-01T00:00:00Z',
  updated_at: '2026-08-01T00:00:00Z',
  ...overrides,
});

const renderCreate = () => {
  const onDone = vi.fn();
  render(<ApiKeyFormModal endpoints={[endpoint()]} onClose={vi.fn()} onDone={onDone} />);
  return { onDone };
};

const renderEdit = (overrides: Partial<ApiKey> = {}) => {
  const key = apiKey(overrides);
  const onDone = vi.fn();
  render(<ApiKeyFormModal endpoints={[endpoint()]} editingKey={key} onClose={vi.fn()} onDone={onDone} />);
  return { key, onDone };
};

const waitForGroups = async () => {
  expect(await screen.findByRole('option', { name: 'team-alpha' })).toBeInTheDocument();
  expect(screen.getByRole('option', { name: 'team-beta' })).toBeInTheDocument();
};

beforeEach(() => {
  vi.clearAllMocks();
  mockedClient.getConcurrencyGroups.mockResolvedValue([
    concurrencyGroup(),
    concurrencyGroup({ id: 'group-b', name: 'team-beta', limits: { wind: 5 } }),
  ]);
  mockedClient.getConcurrencyLoad.mockResolvedValue({
    generated_at: '2026-08-01T00:00:00Z',
    models: [
      { alias: 'core', active: 0, ideal: null },
      { alias: 'wind', active: 0, ideal: null },
    ],
  });
  mockedClient.previewEndpointModels.mockResolvedValue({ aliases: [], count: 0, available: [] });
  mockedClient.createApiKey.mockResolvedValue(apiKey({ id: 'new-key', key: 'sk-new-key' }));
  mockedClient.updateApiKey.mockResolvedValue(apiKey());
  mockedClient.rotateApiKey.mockResolvedValue(apiKey({ key: 'sk-rotated' }));
});

describe('ApiKeyFormModal concurrency section', () => {
  it('renders the group select and existing override rows for an edited key', async () => {
    renderEdit({ concurrency_group_id: 'group-a', concurrency_overrides: { core: 2, wind: null } });
    await waitForGroups();

    expect(mockedClient.getConcurrencyGroups).toHaveBeenCalledTimes(1);
    expect(screen.getByLabelText('Concurrency group')).toHaveValue('group-a');
    expect((screen.getByLabelText('Override model 1') as HTMLInputElement).value).toBe('core');
    expect((screen.getByLabelText('Override limit 1') as HTMLInputElement).value).toBe('2');
    expect((screen.getByLabelText('Override model 2') as HTMLInputElement).value).toBe('wind');
    expect((screen.getByLabelText('Override limit 2') as HTMLInputElement).value).toBe('');
    expect(screen.getByText(/override > group limit > unlimited/)).toBeInTheDocument();
  });

  it('creates a key with the selected group and overrides, sending null for blank limits', async () => {
    renderCreate();
    await waitForGroups();

    fireEvent.change(screen.getByLabelText('Concurrency group'), { target: { value: 'group-a' } });
    fireEvent.change(screen.getByPlaceholderText('e.g. CI runner'), { target: { value: 'CI runner' } });
    fireEvent.click(screen.getByRole('button', { name: /Add override/ }));
    fireEvent.change(screen.getByLabelText('Override model 1'), { target: { value: ' core ' } });
    fireEvent.change(screen.getByLabelText('Override limit 1'), { target: { value: '2' } });
    fireEvent.click(screen.getByRole('button', { name: /Add override/ }));
    fireEvent.change(screen.getByLabelText('Override model 2'), { target: { value: 'wind' } });
    fireEvent.click(screen.getByRole('button', { name: 'Create' }));

    await waitFor(() => expect(mockedClient.createApiKey).toHaveBeenCalledTimes(1));
    expect(mockedClient.createApiKey.mock.calls[0][0]).toEqual({
      endpoint_id: 'ep-1',
      name: 'CI runner',
      description: null,
      concurrency_group_id: 'group-a',
      concurrency_overrides: { core: 2, wind: null },
    });
    expect(await screen.findByText('API Key Created')).toBeInTheDocument();
  });

  it('edits a key, clearing the group and overrides with explicit null and empty map', async () => {
    const { key, onDone } = renderEdit({
      concurrency_group_id: 'group-a',
      concurrency_overrides: { core: 2 },
    });
    await waitForGroups();

    fireEvent.change(screen.getByLabelText('Concurrency group'), { target: { value: '' } });
    fireEvent.click(screen.getByRole('button', { name: 'Remove override 1' }));
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));

    await waitFor(() => expect(mockedClient.updateApiKey).toHaveBeenCalledTimes(1));
    expect(mockedClient.updateApiKey).toHaveBeenCalledWith(key.id, {
      name: key.name,
      description: null,
      endpoint_id: 'ep-1',
      concurrency_group_id: null,
      concurrency_overrides: {},
    });
    await waitFor(() => expect(onDone).toHaveBeenCalled());
  });

  it('offers available model aliases in the override input while allowing manual input', async () => {
    renderCreate();
    await waitForGroups();

    fireEvent.change(screen.getByPlaceholderText('e.g. CI runner'), { target: { value: 'CI runner' } });
    fireEvent.click(screen.getByRole('button', { name: /Add override/ }));
    expect(screen.getByLabelText('Override limit 1')).toHaveAttribute('placeholder', 'Limit');
    const aliasInput = screen.getByLabelText('Override model 1');
    fireEvent.click(aliasInput);

    expect(await screen.findByRole('option', { name: 'core' })).toBeInTheDocument();
    expect(screen.getByRole('option', { name: 'wind' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('option', { name: 'core' }));
    expect(aliasInput).toHaveValue('core');

    fireEvent.change(aliasInput, { target: { value: 'custom-model' } });
    expect(aliasInput).toHaveValue('custom-model');
  });

  it('writes an explicit null override when the limit is cleared', async () => {
    renderEdit({ concurrency_group_id: 'group-a', concurrency_overrides: { core: 2 } });
    await waitForGroups();

    fireEvent.change(screen.getByLabelText('Override limit 1'), { target: { value: '' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));

    await waitFor(() => expect(mockedClient.updateApiKey).toHaveBeenCalledTimes(1));
    expect(mockedClient.updateApiKey.mock.calls[0][1]).toMatchObject({
      concurrency_overrides: { core: null },
    });
  });

  it.each(['0', '-2', '1e3', '1.5', '9007199254740992'])(
    'rejects invalid override limit %s without submitting',
    async (rawLimit) => {
      renderCreate();
      await waitForGroups();

      fireEvent.change(screen.getByPlaceholderText('e.g. CI runner'), { target: { value: 'CI runner' } });
      fireEvent.click(screen.getByRole('button', { name: /Add override/ }));
      fireEvent.change(screen.getByLabelText('Override model 1'), { target: { value: 'core' } });
      fireEvent.change(screen.getByLabelText('Override limit 1'), { target: { value: rawLimit } });
      fireEvent.click(screen.getByRole('button', { name: 'Create' }));

      expect(await screen.findByText(/positive whole number/)).toBeInTheDocument();
      expect(mockedClient.createApiKey).not.toHaveBeenCalled();
    },
  );

  it('rejects duplicate override aliases after trimming', async () => {
    renderCreate();
    await waitForGroups();

    fireEvent.change(screen.getByPlaceholderText('e.g. CI runner'), { target: { value: 'CI runner' } });
    fireEvent.click(screen.getByRole('button', { name: /Add override/ }));
    fireEvent.change(screen.getByLabelText('Override model 1'), { target: { value: ' core ' } });
    fireEvent.change(screen.getByLabelText('Override limit 1'), { target: { value: '2' } });
    fireEvent.click(screen.getByRole('button', { name: /Add override/ }));
    fireEvent.change(screen.getByLabelText('Override model 2'), { target: { value: 'core' } });
    fireEvent.change(screen.getByLabelText('Override limit 2'), { target: { value: '3' } });
    fireEvent.click(screen.getByRole('button', { name: 'Create' }));

    expect(await screen.findByText(/Duplicate concurrency override for model "core"/)).toBeInTheDocument();
    expect(mockedClient.createApiKey).not.toHaveBeenCalled();
  });

  it('rejects an override limit without a model alias', async () => {
    renderCreate();
    await waitForGroups();

    fireEvent.change(screen.getByPlaceholderText('e.g. CI runner'), { target: { value: 'CI runner' } });
    fireEvent.click(screen.getByRole('button', { name: /Add override/ }));
    fireEvent.change(screen.getByLabelText('Override limit 1'), { target: { value: '2' } });
    fireEvent.click(screen.getByRole('button', { name: 'Create' }));

    expect(await screen.findByText(/Enter a model alias for each concurrency override/)).toBeInTheDocument();
    expect(mockedClient.createApiKey).not.toHaveBeenCalled();
  });

  it('ignores fully blank override rows', async () => {
    renderCreate();
    await waitForGroups();

    fireEvent.change(screen.getByPlaceholderText('e.g. CI runner'), { target: { value: 'CI runner' } });
    fireEvent.click(screen.getByRole('button', { name: /Add override/ }));
    fireEvent.click(screen.getByRole('button', { name: /Add override/ }));
    fireEvent.change(screen.getByLabelText('Override model 2'), { target: { value: 'core' } });
    fireEvent.change(screen.getByLabelText('Override limit 2'), { target: { value: '2' } });
    fireEvent.click(screen.getByRole('button', { name: 'Create' }));

    await waitFor(() => expect(mockedClient.createApiKey).toHaveBeenCalledTimes(1));
    expect(mockedClient.createApiKey.mock.calls[0][0]).toEqual({
      endpoint_id: 'ep-1',
      name: 'CI runner',
      description: null,
      concurrency_group_id: null,
      concurrency_overrides: { core: 2 },
    });
  });

  it('keeps the form usable when groups fail to load', async () => {
    mockedClient.getConcurrencyGroups.mockRejectedValue(new Error('boom'));
    renderCreate();

    expect(await screen.findByText(/Could not load concurrency groups: boom/)).toBeInTheDocument();
    expect(screen.getByLabelText('Concurrency group')).toHaveValue('');
    expect(screen.getByRole('option', { name: 'No group (unlimited)' })).toBeInTheDocument();

    fireEvent.change(screen.getByPlaceholderText('e.g. CI runner'), { target: { value: 'CI runner' } });
    fireEvent.click(screen.getByRole('button', { name: 'Create' }));

    await waitFor(() => expect(mockedClient.createApiKey).toHaveBeenCalledTimes(1));
    expect(mockedClient.createApiKey.mock.calls[0][0]).toMatchObject({
      concurrency_group_id: null,
      concurrency_overrides: {},
    });
  });

  it('keeps a saved group visible when the group list is unavailable', async () => {
    mockedClient.getConcurrencyGroups.mockRejectedValue(new Error('offline'));
    renderEdit({ concurrency_group_id: 'group-a' });

    expect(await screen.findByText(/Could not load concurrency groups: offline/)).toBeInTheDocument();
    expect(screen.getByLabelText('Concurrency group')).toHaveValue('group-a');
    expect(screen.getByRole('option', { name: 'Current group (unavailable)' })).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    await waitFor(() => expect(mockedClient.updateApiKey).toHaveBeenCalledTimes(1));
    expect(mockedClient.updateApiKey.mock.calls[0][1]).toMatchObject({
      concurrency_group_id: 'group-a',
    });
  });

  it('keeps a missing saved group selectable after choosing another group', async () => {
    mockedClient.getConcurrencyGroups.mockResolvedValue([
      concurrencyGroup({ id: 'group-b', name: 'team-beta', limits: { wind: 5 } }),
    ]);
    renderEdit({ concurrency_group_id: 'group-a' });

    expect(await screen.findByRole('option', { name: 'Current group (unavailable)' })).toBeInTheDocument();
    const select = screen.getByLabelText('Concurrency group');
    expect(select).toHaveValue('group-a');
    expect(screen.getByRole('option', { name: 'team-beta' })).toBeInTheDocument();

    fireEvent.change(select, { target: { value: 'group-b' } });
    expect(select).toHaveValue('group-b');
    expect(screen.getByRole('option', { name: 'Current group (unavailable)' })).toBeInTheDocument();

    fireEvent.change(select, { target: { value: 'group-a' } });
    expect(select).toHaveValue('group-a');
  });

  it('omits the concurrency section and group lookup when rotating', async () => {
    render(
      <ApiKeyFormModal
        endpoints={[]}
        endpoint={endpoint()}
        rotatingKey={apiKey({ id: 'key-rotate' })}
        onClose={vi.fn()}
        onDone={vi.fn()}
      />,
    );

    expect(screen.queryByLabelText('Concurrency group')).toBeNull();
    expect(screen.queryByText('Overrides')).toBeNull();
    expect(mockedClient.getConcurrencyGroups).not.toHaveBeenCalled();
    expect(mockedClient.getConcurrencyLoad).not.toHaveBeenCalled();
  });
});
