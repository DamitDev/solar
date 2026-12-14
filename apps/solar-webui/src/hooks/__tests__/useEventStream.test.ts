import { renderHook, act } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

// ---- mocks ---------------------------------------------------------------

let socketHandlers: Record<string, ((...args: any[]) => void)[]> = {};
let connectCallback: (() => void) | null = null;

const emit = (eventName: string, payload: any) => {
  for (const cb of socketHandlers[eventName] ?? []) cb(payload);
};

const triggerConnect = () => {
  connectCallback?.();
};

vi.mock('socket.io-client', () => ({
  io: vi.fn(
    () =>
      ({
        on: vi.fn((event: string, cb: any) => {
          if (event === 'connect') connectCallback = cb;
          else (socketHandlers[event] ??= []).push(cb);
        }),
        emit: vi.fn(),
        connected: false,
        disconnect: vi.fn(() => (socketHandlers = {})),
        removeAllListeners: vi.fn(() => (socketHandlers = {})),
      }) as any,
  ),
}));

vi.mock('@/api/client', () => ({
  default: {
    getControlSocketIOUrl: () => 'http://control',
    getSocketIOPath: () => '/socket.io',
    getManagementApiKey: () => 'key',
    getRoutingState: vi.fn(),
  },
}));

// ---- the unit under test -------------------------------------------------

import solarClient from '@/api/client';
import { useEventStream } from '@/hooks/eventStream/useEventStream';

function snapshotPayload(overrides: Partial<any> = {}) {
  return {
    schema_version: 1,
    generated_at: new Date().toISOString(),
    active_requests: [
      { request_id: 'req-running', host_id: 'h1', instance_id: 'i1', status: 'processing' },
      { request_id: 'req-queued', status: 'queued' },
    ],
    instance_states: [{ host_id: 'h1', instance_id: 'i1', data: { busy: true, phase: 'running', active_slots: 1 } }],
    endpoints: [{ id: 'ep1', name: 'Default' }],
    ...overrides,
  };
}

describe('useEventStream snapshot consumer', () => {
  beforeEach(() => {
    socketHandlers = {};
    connectCallback = null;
    vi.clearAllMocks();
  });

  it('gates deltas until the snapshot lands', () => {
    const { result } = renderHook(() => useEventStream());
    // Deltas after connect but before snapshot must be dropped.
    act(() => {
      triggerConnect();
    });
    // A request delta that races the connect while awaiting the snapshot.
    act(() => {
      emit('request_start', { request_id: 'stale', timestamp: new Date().toISOString() });
      emit('instance_state', {
        host_id: 'h1',
        instance_id: 'i1',
        data: { busy: true, phase: 'running', active_slots: 1 },
      });
    });
    expect(result.current.requests.get('stale')).toBeUndefined();
    expect(result.current.instanceStates.get('h1:i1')).toBeUndefined();
  });

  it('applies the snapshot wholesale and then resumes processing deltas', () => {
    const { result } = renderHook(() => useEventStream());
    act(() => {
      triggerConnect();
    });
    act(() => {
      emit('routing_snapshot', snapshotPayload());
    });
    expect(result.current.requests.get('req-running')).toEqual(
      expect.objectContaining({ request_id: 'req-running', status: 'processing' }),
    );
    expect(result.current.requests.get('req-queued')).toEqual(
      expect.objectContaining({ request_id: 'req-queued', status: 'pending' }),
    );
    expect(result.current.instanceStates.get('h1:i1')).toEqual(
      expect.objectContaining({ busy: true, phase: 'running' }),
    );
    expect(result.current.endpoints).toEqual([{ id: 'ep1', name: 'Default' }]);

    // A delta arriving after the snapshot is applied (gating cleared).
    act(() => {
      emit('request_start', { request_id: 'fresh', timestamp: new Date().toISOString() });
      emit('request_routed', {
        request_id: 'fresh',
        host_id: 'h2',
        instance_id: 'i2',
        resolved_model: 'm',
      });
    });
    expect(result.current.requests.get('fresh')?.status).toBe('processing');
    expect(result.current.requests.get('fresh')?.host_id).toBe('h2');
  });

  it('labels a live request with the API key that started it', () => {
    const { result } = renderHook(() => useEventStream());
    act(() => {
      triggerConnect();
    });
    act(() => {
      emit('routing_snapshot', snapshotPayload());
    });
    act(() => {
      emit('request_start', {
        request_id: 'named',
        model: 'm',
        timestamp: new Date().toISOString(),
        api_key_id: 'k1',
        api_key_name: 'team-alpha',
      });
    });

    // The start payload carries the identity; dropping it here would make the
    // ticker call every named key "management key" until the next snapshot.
    expect(result.current.requests.get('named')).toEqual(
      expect.objectContaining({ api_key_id: 'k1', api_key_name: 'team-alpha' }),
    );
  });

  it('does not wipe applied snapshot state when connect fires again', () => {
    const { result } = renderHook(() => useEventStream());
    act(() => {
      triggerConnect();
    });
    act(() => {
      emit('routing_snapshot', snapshotPayload());
    });
    expect(result.current.endpoints).toEqual([{ id: 'ep1', name: 'Default' }]);

    // The server pushes the snapshot during its own connect handling, so the
    // client's `connect` event can fire afterwards (first load, reconnects).
    // It must not wipe the applied state — the next snapshot wholesale-
    // replaces it instead.
    act(() => {
      triggerConnect();
    });
    expect(result.current.endpoints).toEqual([{ id: 'ep1', name: 'Default' }]);
    expect(result.current.requests.get('req-running')).toBeDefined();

    // A subsequent snapshot wholesale-replaces the state.
    act(() => {
      emit('routing_snapshot', snapshotPayload({ endpoints: [{ id: 'ep2', name: 'Other' }], active_requests: [] }));
    });
    expect(result.current.endpoints).toEqual([{ id: 'ep2', name: 'Other' }]);
    expect(result.current.requests.get('req-running')).toBeUndefined();
  });

  it('resumes deltas when connect fires after the snapshot was applied', () => {
    const { result } = renderHook(() => useEventStream());
    act(() => {
      triggerConnect();
    });
    act(() => {
      emit('routing_snapshot', snapshotPayload());
    });
    // The server pushes the snapshot during its own connect handling, so the
    // client's `connect` event can fire afterwards. Re-gating there would
    // drop every delta for the rest of the session.
    act(() => {
      triggerConnect();
    });
    act(() => {
      emit('request_start', { request_id: 'live', timestamp: new Date().toISOString() });
    });
    expect(result.current.requests.get('live')?.status).toBe('pending');
  });

  it('re-gates deltas on disconnect until the next snapshot lands', () => {
    const { result } = renderHook(() => useEventStream());
    act(() => {
      triggerConnect();
    });
    act(() => {
      emit('routing_snapshot', snapshotPayload());
    });
    act(() => {
      emit('disconnect', 'transport close');
    });
    // Stale base after the drop: deltas must not apply onto it.
    act(() => {
      emit('request_start', { request_id: 'stale', timestamp: new Date().toISOString() });
    });
    expect(result.current.requests.get('stale')).toBeUndefined();
    // The fresh snapshot on the reconnected session disarms the gate.
    act(() => {
      emit('routing_snapshot', snapshotPayload());
    });
    act(() => {
      emit('request_start', { request_id: 'fresh', timestamp: new Date().toISOString() });
    });
    expect(result.current.requests.get('fresh')?.status).toBe('pending');
  });
});

describe('useEventStream snapshot watchdog', () => {
  beforeEach(() => {
    socketHandlers = {};
    connectCallback = null;
    vi.clearAllMocks();
  });

  it('drops a REST fallback reply that loses the race to a later snapshot', async () => {
    let resolveRest!: (snap: any) => void;
    vi.mocked(solarClient.getRoutingState).mockImplementation(
      () => new Promise((resolve) => (resolveRest = resolve)) as any,
    );
    vi.useFakeTimers();
    try {
      const { result } = renderHook(() => useEventStream());
      act(() => {
        triggerConnect();
      });
      // Tick 1 asks the server for a fresh snapshot; tick 2 falls back to REST
      // while the delta gate is still armed.
      act(() => void vi.advanceTimersByTime(30_000));
      act(() => void vi.advanceTimersByTime(30_000));
      expect(solarClient.getRoutingState).toHaveBeenCalledTimes(1);

      // The WS snapshot lands first and disarms the gate.
      act(() => {
        emit('routing_snapshot', snapshotPayload());
      });
      expect(result.current.endpoints).toEqual([{ id: 'ep1', name: 'Default' }]);

      // The older REST reply resolves afterwards. Applying it would replace the
      // newer base with a request list from before the snapshot.
      await act(async () => {
        resolveRest(
          snapshotPayload({
            endpoints: [{ id: 'ep-stale', name: 'Stale' }],
            active_requests: [],
          }),
        );
        await Promise.resolve();
      });

      expect(result.current.endpoints).toEqual([{ id: 'ep1', name: 'Default' }]);
      expect(result.current.requests.get('req-running')).toBeDefined();
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('useEventStream handler registry', () => {
  beforeEach(() => {
    socketHandlers = {};
    connectCallback = null;
    vi.clearAllMocks();
  });

  it('routes events through a consumer-registered handler via registerHandler', () => {
    const custom = vi.fn();
    const { result } = renderHook(() => useEventStream());
    act(() => {
      triggerConnect();
      // Override a bound built-in event with a consumer handler.
      result.current.registerHandler('host_status', custom);
    });
    act(() => {
      emit('host_status', { host_id: 'h1', status: 'online' });
    });
    expect(custom).toHaveBeenCalledTimes(1);
    expect(custom.mock.calls[0][0]).toMatchObject({ type: 'host_status', data: { host_id: 'h1' } });
  });

  it('no-ops without crashing for an event type with no registered handler', () => {
    const { result } = renderHook(() => useEventStream());
    act(() => {
      triggerConnect();
    });
    expect(() => {
      act(() => {
        emit('request_start', { request_id: 'never-gated' });
      });
    }).not.toThrow();
    expect(result.current.requests.get('never-gated')).toBeUndefined();
  });
});
