import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import solarClient from '@/api/client';
import type { ConcurrencyGroup, ConcurrencyIdeal, ConcurrencyLoadResponse } from '@/api/types';
import { ConcurrencyPage } from '@/components/concurrency/ConcurrencyPage';

vi.mock('@/api/client', () => ({
  default: {
    getConcurrencyGroups: vi.fn(),
    createConcurrencyGroup: vi.fn(),
    updateConcurrencyGroup: vi.fn(),
    deleteConcurrencyGroup: vi.fn(),
    getConcurrencyIdeals: vi.fn(),
    putConcurrencyIdeal: vi.fn(),
    deleteConcurrencyIdeal: vi.fn(),
    getConcurrencyLoad: vi.fn(),
  },
}));

const mockedClient = vi.mocked(solarClient);

const group = (overrides: Partial<ConcurrencyGroup> = {}): ConcurrencyGroup => ({
  id: 'group-a',
  name: 'team-alpha',
  limits: { core: 2, wind: 5 },
  created_at: '2026-08-01T00:00:00Z',
  updated_at: '2026-08-01T00:00:00Z',
  ...overrides,
});

const ideal = (overrides: Partial<ConcurrencyIdeal> = {}): ConcurrencyIdeal => ({
  alias: 'core',
  ideal: 2,
  created_at: '2026-08-01T00:00:00Z',
  updated_at: '2026-08-01T00:00:00Z',
  ...overrides,
});

const loadResponse = (models: ConcurrencyLoadResponse['models']): ConcurrencyLoadResponse => ({
  generated_at: '2026-08-01T00:00:00Z',
  models,
});

const defaultModels: ConcurrencyLoadResponse['models'] = [
  { alias: 'core', active: 2, ideal: 2 },
  { alias: 'wind', active: 0, ideal: null },
];

function captureIntervalCallbacks() {
  const callbacks: Array<() => void> = [];
  let nextTimerId = 1;
  const setIntervalSpy = vi.spyOn(window, 'setInterval').mockImplementation(((handler: TimerHandler) => {
    if (typeof handler === 'function') callbacks.push(handler as () => void);
    return nextTimerId++;
  }) as typeof window.setInterval);
  const clearIntervalSpy = vi.spyOn(window, 'clearInterval').mockImplementation(() => {});
  return { callbacks, setIntervalSpy, clearIntervalSpy };
}

beforeEach(() => {
  vi.clearAllMocks();
  mockedClient.getConcurrencyGroups.mockResolvedValue([group()]);
  mockedClient.getConcurrencyIdeals.mockResolvedValue([ideal()]);
  mockedClient.getConcurrencyLoad.mockResolvedValue(loadResponse(defaultModels));
  mockedClient.createConcurrencyGroup.mockResolvedValue(
    group({ id: 'group-b', name: 'team-beta', limits: { wind: 5 } }),
  );
  mockedClient.updateConcurrencyGroup.mockResolvedValue(group({ name: 'team-alpha 2', limits: { core: 3 } }));
  mockedClient.deleteConcurrencyGroup.mockResolvedValue({
    message: "Concurrency group 'group-a' deleted",
    id: 'group-a',
  });
  mockedClient.putConcurrencyIdeal.mockResolvedValue(ideal({ ideal: 4 }));
  mockedClient.deleteConcurrencyIdeal.mockResolvedValue({
    message: "Concurrency ideal 'core' deleted",
    alias: 'core',
  });
});

describe('ConcurrencyPage', () => {
  it('renders live load rows, ideals and groups', async () => {
    render(<ConcurrencyPage />);

    expect(await screen.findByText('team-alpha')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Live model load' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Per-model ideals' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Concurrency groups' })).toBeInTheDocument();
    expect(screen.getByText('core: 2')).toBeInTheDocument();
    expect(screen.getByText('wind: 5')).toBeInTheDocument();
    expect(screen.getByText('At/above ideal')).toBeInTheDocument();
    expect(screen.getByText('Unlimited')).toBeInTheDocument();
    expect((screen.getByLabelText('Ideal for core') as HTMLInputElement).value).toBe('2');
    expect(mockedClient.getConcurrencyGroups).toHaveBeenCalledTimes(1);
    expect(mockedClient.getConcurrencyIdeals).toHaveBeenCalledTimes(1);
    expect(mockedClient.getConcurrencyLoad).toHaveBeenCalledTimes(1);
  });

  it('saves and removes a per-model ideal', async () => {
    render(<ConcurrencyPage />);
    const input = await screen.findByLabelText('Ideal for core');
    expect((input as HTMLInputElement).value).toBe('2');

    mockedClient.getConcurrencyLoad.mockResolvedValue(
      loadResponse([
        { alias: 'core', active: 2, ideal: 4 },
        { alias: 'wind', active: 0, ideal: null },
      ]),
    );
    mockedClient.getConcurrencyIdeals.mockResolvedValue([ideal({ ideal: 4 })]);
    fireEvent.change(input, { target: { value: '4' } });
    fireEvent.click(screen.getByLabelText('Save ideal for core'));

    await waitFor(() => expect(mockedClient.putConcurrencyIdeal).toHaveBeenCalledWith('core', 4));
    await waitFor(() => expect((screen.getByLabelText('Ideal for core') as HTMLInputElement).value).toBe('4'));
    expect(screen.getByText('Below ideal')).toBeInTheDocument();

    mockedClient.getConcurrencyLoad.mockResolvedValue(
      loadResponse([
        { alias: 'core', active: 2, ideal: null },
        { alias: 'wind', active: 0, ideal: null },
      ]),
    );
    mockedClient.getConcurrencyIdeals.mockResolvedValue([]);
    fireEvent.click(screen.getByLabelText('Remove ideal for core'));

    await waitFor(() => expect(mockedClient.deleteConcurrencyIdeal).toHaveBeenCalledWith('core'));
    await waitFor(() => expect((screen.getByLabelText('Ideal for core') as HTMLInputElement).value).toBe(''));
    expect(screen.getByLabelText('Remove ideal for core')).toBeDisabled();
  });

  it.each(['0', '-2', '1e3', '1.5', '9007199254740992'])(
    'rejects invalid ideal %s without calling the API',
    async (rawIdeal) => {
      render(<ConcurrencyPage />);
      const input = await screen.findByLabelText('Ideal for core');

      fireEvent.change(input, { target: { value: rawIdeal } });
      fireEvent.click(screen.getByLabelText('Save ideal for core'));

      expect(await screen.findByText('Enter a positive whole number.')).toBeInTheDocument();
      expect(mockedClient.putConcurrencyIdeal).not.toHaveBeenCalled();
    },
  );

  it('accepts an ideal of 1', async () => {
    render(<ConcurrencyPage />);
    const input = await screen.findByLabelText('Ideal for core');

    fireEvent.change(input, { target: { value: '1' } });
    fireEvent.click(screen.getByLabelText('Save ideal for core'));

    await waitFor(() => expect(mockedClient.putConcurrencyIdeal).toHaveBeenCalledWith('core', 1));
  });

  it('creates a group with a limits map', async () => {
    render(<ConcurrencyPage />);
    await screen.findByText('team-alpha');

    fireEvent.click(screen.getByRole('button', { name: 'New group' }));
    expect(screen.getByRole('heading', { name: 'New group' })).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Group name'), { target: { value: ' team-beta ' } });
    fireEvent.click(screen.getByRole('button', { name: /Add limit/ }));
    fireEvent.change(screen.getByLabelText('Group limit model 1'), { target: { value: ' wind ' } });
    fireEvent.change(screen.getByLabelText('Group limit value 1'), { target: { value: '5' } });

    mockedClient.getConcurrencyGroups.mockResolvedValue([
      group(),
      group({ id: 'group-b', name: 'team-beta', limits: { wind: 5 } }),
    ]);
    fireEvent.click(screen.getByRole('button', { name: 'Create' }));

    await waitFor(() =>
      expect(mockedClient.createConcurrencyGroup).toHaveBeenCalledWith({ name: 'team-beta', limits: { wind: 5 } }),
    );
    await waitFor(() => expect(screen.queryByRole('heading', { name: 'New group' })).toBeNull());
    expect(await screen.findByText('team-beta')).toBeInTheDocument();
  });

  it('edits a group and replaces its limits map', async () => {
    render(<ConcurrencyPage />);
    await screen.findByText('team-alpha');

    fireEvent.click(screen.getByLabelText('Edit group team-alpha'));
    expect(screen.getByRole('heading', { name: 'Edit group' })).toBeInTheDocument();
    expect(screen.getByLabelText('Group name')).toHaveValue('team-alpha');
    expect(screen.getByLabelText('Group limit model 1')).toHaveValue('core');
    expect((screen.getByLabelText('Group limit value 1') as HTMLInputElement).value).toBe('2');
    expect(screen.getByLabelText('Group limit model 2')).toHaveValue('wind');

    fireEvent.change(screen.getByLabelText('Group name'), { target: { value: 'team-alpha 2' } });
    fireEvent.change(screen.getByLabelText('Group limit value 1'), { target: { value: '3' } });
    fireEvent.click(screen.getByLabelText('Remove limit 2'));

    mockedClient.getConcurrencyGroups.mockResolvedValue([group({ name: 'team-alpha 2', limits: { core: 3 } })]);
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));

    await waitFor(() =>
      expect(mockedClient.updateConcurrencyGroup).toHaveBeenCalledWith('group-a', {
        name: 'team-alpha 2',
        limits: { core: 3 },
      }),
    );
    await waitFor(() => expect(screen.queryByRole('heading', { name: 'Edit group' })).toBeNull());
    expect(await screen.findByText('team-alpha 2')).toBeInTheDocument();
    expect(screen.getByText('core: 3')).toBeInTheDocument();
  });

  it.each(['0', '-2', '1e3', '1.5', '9007199254740992', ''])(
    'rejects invalid group limit %s without calling the API',
    async (rawLimit) => {
      render(<ConcurrencyPage />);
      await screen.findByText('team-alpha');

      fireEvent.click(screen.getByRole('button', { name: 'New group' }));
      fireEvent.change(screen.getByLabelText('Group name'), { target: { value: 'team-beta' } });
      fireEvent.click(screen.getByRole('button', { name: /Add limit/ }));
      fireEvent.change(screen.getByLabelText('Group limit model 1'), { target: { value: 'core' } });
      fireEvent.change(screen.getByLabelText('Group limit value 1'), { target: { value: rawLimit } });
      fireEvent.click(screen.getByRole('button', { name: 'Create' }));

      expect(await screen.findByText(/positive whole number/)).toBeInTheDocument();
      expect(mockedClient.createConcurrencyGroup).not.toHaveBeenCalled();
    },
  );

  it('rejects duplicate group limit aliases after trimming', async () => {
    render(<ConcurrencyPage />);
    await screen.findByText('team-alpha');

    fireEvent.click(screen.getByRole('button', { name: 'New group' }));
    fireEvent.change(screen.getByLabelText('Group name'), { target: { value: 'team-beta' } });
    fireEvent.click(screen.getByRole('button', { name: /Add limit/ }));
    fireEvent.change(screen.getByLabelText('Group limit model 1'), { target: { value: ' core ' } });
    fireEvent.change(screen.getByLabelText('Group limit value 1'), { target: { value: '2' } });
    fireEvent.click(screen.getByRole('button', { name: /Add limit/ }));
    fireEvent.change(screen.getByLabelText('Group limit model 2'), { target: { value: 'core' } });
    fireEvent.change(screen.getByLabelText('Group limit value 2'), { target: { value: '3' } });
    fireEvent.click(screen.getByRole('button', { name: 'Create' }));

    expect(await screen.findByText(/Duplicate limit for model "core"/)).toBeInTheDocument();
    expect(mockedClient.createConcurrencyGroup).not.toHaveBeenCalled();
  });

  it('rejects a group limit without a model alias and requires a group name', async () => {
    render(<ConcurrencyPage />);
    await screen.findByText('team-alpha');

    fireEvent.click(screen.getByRole('button', { name: 'New group' }));
    fireEvent.click(screen.getByRole('button', { name: 'Create' }));
    expect(await screen.findByText('Group name is required.')).toBeInTheDocument();
    expect(mockedClient.createConcurrencyGroup).not.toHaveBeenCalled();

    fireEvent.change(screen.getByLabelText('Group name'), { target: { value: 'team-beta' } });
    fireEvent.click(screen.getByRole('button', { name: /Add limit/ }));
    fireEvent.change(screen.getByLabelText('Group limit value 1'), { target: { value: '2' } });
    fireEvent.click(screen.getByRole('button', { name: 'Create' }));

    expect(await screen.findByText('Enter a model alias for each group limit.')).toBeInTheDocument();
    expect(mockedClient.createConcurrencyGroup).not.toHaveBeenCalled();
  });

  it('ignores fully blank group limit rows', async () => {
    render(<ConcurrencyPage />);
    await screen.findByText('team-alpha');

    fireEvent.click(screen.getByRole('button', { name: 'New group' }));
    fireEvent.change(screen.getByLabelText('Group name'), { target: { value: 'team-beta' } });
    fireEvent.click(screen.getByRole('button', { name: /Add limit/ }));
    fireEvent.click(screen.getByRole('button', { name: /Add limit/ }));
    fireEvent.change(screen.getByLabelText('Group limit model 2'), { target: { value: 'wind' } });
    fireEvent.change(screen.getByLabelText('Group limit value 2'), { target: { value: '5' } });

    mockedClient.getConcurrencyGroups.mockResolvedValue([
      group(),
      group({ id: 'group-b', name: 'team-beta', limits: { wind: 5 } }),
    ]);
    fireEvent.click(screen.getByRole('button', { name: 'Create' }));

    await waitFor(() =>
      expect(mockedClient.createConcurrencyGroup).toHaveBeenCalledWith({ name: 'team-beta', limits: { wind: 5 } }),
    );
    await waitFor(() => expect(screen.queryByRole('heading', { name: 'New group' })).toBeNull());
  });

  it('offers model alias suggestions in group limit inputs while allowing manual input', async () => {
    render(<ConcurrencyPage />);
    await screen.findByText('team-alpha');

    fireEvent.click(screen.getByRole('button', { name: 'New group' }));
    fireEvent.click(screen.getByRole('button', { name: /Add limit/ }));
    expect(screen.getByLabelText('Group limit value 1')).toHaveAttribute('placeholder', 'Limit');
    const aliasInput = screen.getByLabelText('Group limit model 1');
    fireEvent.click(aliasInput);

    expect(await screen.findByRole('option', { name: 'core' })).toBeInTheDocument();
    expect(screen.getByRole('option', { name: 'wind' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('option', { name: 'wind' }));
    expect(aliasInput).toHaveValue('wind');

    fireEvent.change(aliasInput, { target: { value: 'manual-alias' } });
    expect(aliasInput).toHaveValue('manual-alias');
  });

  it('deletes a group after confirmation and explains the key impact', async () => {
    render(<ConcurrencyPage />);
    await screen.findByText('team-alpha');

    fireEvent.click(screen.getByLabelText('Delete group team-alpha'));
    expect(screen.getByRole('heading', { name: 'Delete concurrency group' })).toBeInTheDocument();
    expect(screen.getByText(/become unlimited/)).toBeInTheDocument();

    mockedClient.getConcurrencyGroups.mockResolvedValue([]);
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));

    await waitFor(() => expect(mockedClient.deleteConcurrencyGroup).toHaveBeenCalledWith('group-a'));
    await waitFor(() => expect(screen.queryByRole('heading', { name: 'Delete concurrency group' })).toBeNull());
    await waitFor(() => expect(screen.queryByText('team-alpha')).toBeNull());
    expect(await screen.findByText('No concurrency groups yet')).toBeInTheDocument();
  });

  it('refreshes groups, ideals and load through the Refresh button', async () => {
    render(<ConcurrencyPage />);
    await screen.findByText('team-alpha');
    mockedClient.getConcurrencyGroups.mockClear();
    mockedClient.getConcurrencyIdeals.mockClear();
    mockedClient.getConcurrencyLoad.mockClear();

    fireEvent.click(screen.getByRole('button', { name: /Refresh/ }));

    await waitFor(() => expect(mockedClient.getConcurrencyLoad).toHaveBeenCalledTimes(1));
    expect(mockedClient.getConcurrencyGroups).toHaveBeenCalledTimes(1);
    expect(mockedClient.getConcurrencyIdeals).toHaveBeenCalledTimes(1);
  });

  it('polls only live load on the interval, updates the table, respects hidden tabs, and clears the interval on unmount', async () => {
    const { callbacks, setIntervalSpy, clearIntervalSpy } = captureIntervalCallbacks();
    try {
      const { unmount } = render(<ConcurrencyPage />);
      await screen.findByText('team-alpha');
      expect(setIntervalSpy).toHaveBeenCalledWith(expect.any(Function), 3000);
      const timerCallIndex = setIntervalSpy.mock.calls.findIndex(([, delay]) => delay === 3000);
      const timerId = setIntervalSpy.mock.results[timerCallIndex]?.value as number;

      mockedClient.getConcurrencyGroups.mockClear();
      mockedClient.getConcurrencyIdeals.mockClear();
      mockedClient.getConcurrencyLoad.mockClear();
      mockedClient.getConcurrencyLoad.mockResolvedValueOnce(
        loadResponse([
          { alias: 'core', active: 5, ideal: 2 },
          { alias: 'wind', active: 0, ideal: null },
        ]),
      );

      callbacks[0]();
      await waitFor(() => expect(mockedClient.getConcurrencyLoad).toHaveBeenCalledTimes(1));
      const liveTable = screen.getAllByRole('table')[0];
      await waitFor(() => {
        const row = within(liveTable).getByText('core').closest('tr');
        expect(row).not.toBeNull();
        expect(within(row as HTMLElement).getByText('5')).toBeInTheDocument();
      });
      expect(mockedClient.getConcurrencyGroups).not.toHaveBeenCalled();
      expect(mockedClient.getConcurrencyIdeals).not.toHaveBeenCalled();

      mockedClient.getConcurrencyLoad.mockResolvedValueOnce(
        loadResponse([
          { alias: 'core', active: 6, ideal: 2 },
          { alias: 'wind', active: 0, ideal: null },
        ]),
      );
      callbacks[0]();
      await waitFor(() => expect(within(liveTable).getByText('6')).toBeInTheDocument());
      expect(mockedClient.getConcurrencyLoad).toHaveBeenCalledTimes(2);

      const hiddenSpy = vi.spyOn(document, 'hidden', 'get').mockReturnValue(true);
      try {
        callbacks[0]();
        expect(mockedClient.getConcurrencyLoad).toHaveBeenCalledTimes(2);
      } finally {
        hiddenSpy.mockRestore();
      }

      unmount();
      expect(clearIntervalSpy).toHaveBeenCalledWith(timerId);
    } finally {
      setIntervalSpy.mockRestore();
      clearIntervalSpy.mockRestore();
    }
  });

  it('clears a poll error after a later poll succeeds', async () => {
    const { callbacks, setIntervalSpy, clearIntervalSpy } = captureIntervalCallbacks();
    try {
      render(<ConcurrencyPage />);
      await screen.findByText('team-alpha');
      mockedClient.getConcurrencyLoad.mockRejectedValueOnce(new Error('poll down'));

      callbacks[0]();
      expect(await screen.findByRole('alert')).toHaveTextContent('poll down');

      mockedClient.getConcurrencyLoad.mockResolvedValueOnce(
        loadResponse([
          { alias: 'core', active: 2, ideal: 2 },
          { alias: 'wind', active: 0, ideal: null },
        ]),
      );
      callbacks[0]();
      await waitFor(() => expect(screen.queryByRole('alert')).toBeNull());
    } finally {
      setIntervalSpy.mockRestore();
      clearIntervalSpy.mockRestore();
    }
  });

  it('skips overlapping polls while a load request is pending and ignores stale responses', async () => {
    const { callbacks, setIntervalSpy, clearIntervalSpy } = captureIntervalCallbacks();
    try {
      render(<ConcurrencyPage />);
      await screen.findByText('team-alpha');
      mockedClient.getConcurrencyLoad.mockClear();

      let resolveSlow!: (value: ConcurrencyLoadResponse) => void;
      const slow = new Promise<ConcurrencyLoadResponse>((resolve) => {
        resolveSlow = resolve;
      });
      mockedClient.getConcurrencyLoad.mockImplementationOnce(() => slow);

      callbacks[0]();
      expect(mockedClient.getConcurrencyLoad).toHaveBeenCalledTimes(1);
      callbacks[0]();
      expect(mockedClient.getConcurrencyLoad).toHaveBeenCalledTimes(1);

      mockedClient.getConcurrencyLoad.mockResolvedValueOnce(
        loadResponse([
          { alias: 'core', active: 9, ideal: 2 },
          { alias: 'wind', active: 0, ideal: null },
        ]),
      );
      fireEvent.click(screen.getByRole('button', { name: /Refresh/ }));
      await waitFor(() => expect(mockedClient.getConcurrencyLoad).toHaveBeenCalledTimes(2));
      const liveTable = screen.getAllByRole('table')[0];
      await waitFor(() => expect(within(liveTable).getByText('9')).toBeInTheDocument());

      await act(async () => {
        resolveSlow(
          loadResponse([
            { alias: 'core', active: 77, ideal: 2 },
            { alias: 'wind', active: 0, ideal: null },
          ]),
        );
        await Promise.resolve();
      });
      expect(within(liveTable).queryByText('77')).toBeNull();
      expect(within(liveTable).getByText('9')).toBeInTheDocument();
    } finally {
      setIntervalSpy.mockRestore();
      clearIntervalSpy.mockRestore();
    }
  });

  it('does not fetch after unmount when a pending ideal save resolves', async () => {
    let resolveSave!: (value: ConcurrencyIdeal) => void;
    const pending = new Promise<ConcurrencyIdeal>((resolve) => {
      resolveSave = resolve;
    });
    mockedClient.putConcurrencyIdeal.mockImplementationOnce(() => pending);

    const { unmount } = render(<ConcurrencyPage />);
    await screen.findByLabelText('Ideal for core');
    fireEvent.click(screen.getByLabelText('Save ideal for core'));
    expect(mockedClient.putConcurrencyIdeal).toHaveBeenCalledWith('core', 2);

    mockedClient.getConcurrencyGroups.mockClear();
    mockedClient.getConcurrencyIdeals.mockClear();
    mockedClient.getConcurrencyLoad.mockClear();
    unmount();

    await act(async () => {
      resolveSave(ideal({ ideal: 2 }));
      await Promise.resolve();
    });
    expect(mockedClient.getConcurrencyGroups).not.toHaveBeenCalled();
    expect(mockedClient.getConcurrencyIdeals).not.toHaveBeenCalled();
    expect(mockedClient.getConcurrencyLoad).not.toHaveBeenCalled();
  });

  it('keeps busy state per ideal row while another row request settles', async () => {
    let resolveCore!: (value: ConcurrencyIdeal) => void;
    let resolveWind!: (value: ConcurrencyIdeal) => void;
    const corePending = new Promise<ConcurrencyIdeal>((resolve) => {
      resolveCore = resolve;
    });
    const windPending = new Promise<ConcurrencyIdeal>((resolve) => {
      resolveWind = resolve;
    });
    mockedClient.putConcurrencyIdeal.mockImplementation((alias) => (alias === 'core' ? corePending : windPending));

    render(<ConcurrencyPage />);
    await screen.findByText('team-alpha');

    fireEvent.click(screen.getByLabelText('Save ideal for core'));
    fireEvent.change(screen.getByLabelText('Ideal for wind'), { target: { value: '3' } });
    fireEvent.click(screen.getByLabelText('Save ideal for wind'));
    expect(mockedClient.putConcurrencyIdeal).toHaveBeenCalledWith('wind', 3);

    expect(screen.getByLabelText('Ideal for core')).toBeDisabled();
    expect(screen.getByLabelText('Ideal for wind')).toBeDisabled();
    expect(screen.getByLabelText('Save ideal for core')).toBeDisabled();
    expect(screen.getByLabelText('Save ideal for wind')).toBeDisabled();

    await act(async () => {
      resolveCore(ideal({ alias: 'core', ideal: 2 }));
      await Promise.resolve();
    });
    await waitFor(() => expect(screen.getByLabelText('Save ideal for core')).not.toBeDisabled());
    expect(screen.getByLabelText('Ideal for core')).not.toBeDisabled();
    expect(screen.getByLabelText('Ideal for wind')).toBeDisabled();
    expect(screen.getByLabelText('Save ideal for wind')).toBeDisabled();

    await act(async () => {
      resolveWind(ideal({ alias: 'wind', ideal: 3 }));
      await Promise.resolve();
    });
    await waitFor(() => expect(screen.getByLabelText('Save ideal for wind')).not.toBeDisabled());
    expect(screen.getByLabelText('Ideal for wind')).not.toBeDisabled();
  });

  it('shows an error and clears busy state when saving or removing an ideal fails', async () => {
    render(<ConcurrencyPage />);
    await screen.findByText('team-alpha');

    mockedClient.putConcurrencyIdeal.mockRejectedValueOnce(new Error('save failed'));
    fireEvent.click(screen.getByLabelText('Save ideal for core'));
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('save failed'));
    expect(screen.getByLabelText('Save ideal for core')).not.toBeDisabled();
    expect(screen.getByLabelText('Ideal for core')).not.toBeDisabled();

    mockedClient.deleteConcurrencyIdeal.mockRejectedValueOnce(new Error('remove failed'));
    fireEvent.click(screen.getByLabelText('Remove ideal for core'));
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('remove failed'));
    expect(screen.getByLabelText('Save ideal for core')).not.toBeDisabled();
  });

  it('falls back to configured ideals when load.models is malformed', async () => {
    mockedClient.getConcurrencyLoad.mockResolvedValue({
      generated_at: '2026-08-01T00:00:00Z',
      models: 42 as unknown as ConcurrencyLoadResponse['models'],
    });

    render(<ConcurrencyPage />);

    expect(await screen.findByLabelText('Ideal for core')).toBeInTheDocument();
    const liveTable = screen.getAllByRole('table')[0];
    const row = within(liveTable).getByText('core').closest('tr');
    expect(row).not.toBeNull();
    expect(within(row as HTMLElement).getByText('0')).toBeInTheDocument();
  });

  it('shows an error banner and supports retry when loading fails', async () => {
    mockedClient.getConcurrencyGroups.mockRejectedValueOnce(new Error('groups down'));
    render(<ConcurrencyPage />);

    expect(await screen.findByRole('alert')).toHaveTextContent('groups down');
    expect(screen.getByText('Concurrency data unavailable')).toBeInTheDocument();

    mockedClient.getConcurrencyGroups.mockResolvedValue([group()]);
    fireEvent.click(screen.getByRole('button', { name: /Retry/ }));

    await waitFor(() => expect(mockedClient.getConcurrencyGroups).toHaveBeenCalledTimes(2));
    expect(await screen.findByText('team-alpha')).toBeInTheDocument();
  });

  it('disables Retry while a refresh is in progress', async () => {
    mockedClient.getConcurrencyGroups.mockRejectedValueOnce(new Error('groups down'));
    render(<ConcurrencyPage />);
    await screen.findByRole('alert');

    let resolveGroups!: (value: ConcurrencyGroup[]) => void;
    const pending = new Promise<ConcurrencyGroup[]>((resolve) => {
      resolveGroups = resolve;
    });
    mockedClient.getConcurrencyGroups.mockImplementationOnce(() => pending);
    fireEvent.click(screen.getByRole('button', { name: /Retry/ }));

    expect(screen.getByRole('button', { name: /Retry/ })).toBeDisabled();
    await act(async () => {
      resolveGroups([group()]);
      await Promise.resolve();
    });
    await waitFor(() => expect(screen.queryByRole('alert')).toBeNull());
    expect(screen.getByText('team-alpha')).toBeInTheDocument();
  });

  it('keeps the New group modal open and clears pending state when creation fails', async () => {
    let rejectCreate!: (reason?: unknown) => void;
    const pending = new Promise<ConcurrencyGroup>((_, reject) => {
      rejectCreate = reject;
    });
    mockedClient.createConcurrencyGroup.mockImplementationOnce(() => pending);
    render(<ConcurrencyPage />);
    await screen.findByText('team-alpha');

    fireEvent.click(screen.getByRole('button', { name: 'New group' }));
    fireEvent.change(screen.getByLabelText('Group name'), { target: { value: 'team-beta' } });
    fireEvent.click(screen.getByRole('button', { name: 'Create' }));

    expect(screen.getByRole('button', { name: 'Saving...' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeDisabled();

    await act(async () => {
      rejectCreate(new Error('create failed'));
      await Promise.resolve();
    });
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('create failed'));
    expect(screen.getByRole('heading', { name: 'New group' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Create' })).not.toBeDisabled();
  });

  it('shows an error in the Edit group modal when updating fails', async () => {
    mockedClient.updateConcurrencyGroup.mockRejectedValueOnce(new Error('update failed'));
    render(<ConcurrencyPage />);
    await screen.findByText('team-alpha');

    fireEvent.click(screen.getByLabelText('Edit group team-alpha'));
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));

    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('update failed'));
    expect(screen.getByRole('heading', { name: 'Edit group' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Save' })).not.toBeDisabled();
  });

  it('shows an error and clears pending state when group deletion fails', async () => {
    let rejectDelete!: (reason?: unknown) => void;
    const pending = new Promise<{ message: string; id: string }>((_, reject) => {
      rejectDelete = reject;
    });
    mockedClient.deleteConcurrencyGroup.mockImplementationOnce(() => pending);
    render(<ConcurrencyPage />);
    await screen.findByText('team-alpha');

    fireEvent.click(screen.getByLabelText('Delete group team-alpha'));
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));

    expect(screen.getByRole('button', { name: 'Deleting...' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeDisabled();

    await act(async () => {
      rejectDelete(new Error('delete failed'));
      await Promise.resolve();
    });
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('delete failed'));
    expect(screen.getByRole('heading', { name: 'Delete concurrency group' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Delete' })).not.toBeDisabled();
  });
});
