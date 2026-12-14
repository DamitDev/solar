import { describe, expect, it } from 'vitest';
import { applyRoutingSnapshot, handleRoutingConcurrency } from '@/hooks/eventStream/eventHandlers/instanceState';
import type { DispatchContext } from '@/hooks/eventStream/eventHandlers/types';
import type { RoutingState } from '@/api/types';
import type { InstanceStateData, RequestState } from '@/hooks/eventStream/useEventStream';

/** A minimal stand-in for the hook's dispatch context. */
function makeCtx() {
  const state = {
    requests: new Map<string, RequestState>(),
    instanceStates: new Map<string, InstanceStateData>(),
    endpoints: [],
    aggregates: null as RoutingState['aggregates'] | null,
    concurrency: {} as Record<string, { api_key_id: string | null; api_key_name: string | null; count: number }[]>,
    instanceStateStaleMs: 60_000,
    awaitingSnapshot: true,
  };
  const ctx = {
    setRequests: (updater: (prev: Map<string, RequestState>) => Map<string, RequestState>) => {
      state.requests = updater(state.requests);
    },
    setInstanceStates: (updater: (prev: Map<string, InstanceStateData>) => Map<string, InstanceStateData>) => {
      state.instanceStates = updater(state.instanceStates);
    },
    setEndpoints: (updater: (prev: never[]) => never[]) => {
      state.endpoints = updater(state.endpoints);
    },
    setAggregates: (aggregates: RoutingState['aggregates'] | null) => {
      state.aggregates = aggregates;
    },
    setConcurrency: (counts: typeof state.concurrency) => {
      state.concurrency = counts;
    },
    concurrencyStampRef: {
      current: 0,
    },
    setInstanceStateStaleMs: (ms: number) => {
      state.instanceStateStaleMs = ms;
    },
    awaitingSnapshotRef: {
      get current() {
        return state.awaitingSnapshot;
      },
      set current(value: boolean) {
        state.awaitingSnapshot = value;
      },
    },
    handlersRef: { current: {} },
    snapshotListenersRef: { current: new Set() },
  } as unknown as DispatchContext;
  return { ctx, state };
}

const aggregates = {
  by_instance: {},
  by_host: {},
  by_model: { 'qwen-7b': 1 },
  by_endpoint: { ep1: 1 },
  by_model_user: { 'qwen-7b': [{ api_key_id: 'k1', api_key_name: 'team-alpha', count: 1 }] },
  queued: 0,
  processing: 1,
  errored: 0,
};

function snapshot(overrides: Partial<RoutingState> = {}): RoutingState {
  return {
    schema_version: 1,
    generated_at: '2026-12-07T10:00:00Z',
    instance_state_stale_after_s: 30,
    instance_states: [],
    active_requests: [
      {
        request_id: 'r1',
        model: 'qwen-7b',
        endpoint: '/v1/chat/completions',
        endpoint_id: 'ep1',
        api_key_id: 'k1',
        api_key_name: 'team-alpha',
        status: 'processing',
      },
    ],
    aggregates,
    endpoints: [],
    ...overrides,
  };
}

describe('applyRoutingSnapshot', () => {
  it('replaces the request map, dropping ghosts the server no longer reports', () => {
    const { ctx, state } = makeCtx();
    state.requests = new Map([
      ['ghost', { request_id: 'ghost', status: 'processing', timestamp: 't' }],
      ['r1', { request_id: 'r1', status: 'processing', timestamp: 't' }],
    ]);

    applyRoutingSnapshot(snapshot(), ctx);

    expect([...state.requests.keys()]).toEqual(['r1']);
  });

  it('carries the API key identity and the endpoint id onto each request', () => {
    const { ctx, state } = makeCtx();

    applyRoutingSnapshot(snapshot(), ctx);

    expect(state.requests.get('r1')).toMatchObject({
      api_key_id: 'k1',
      api_key_name: 'team-alpha',
      endpoint_id: 'ep1',
      status: 'processing',
    });
  });

  it('seeds the concurrency counts and the server-owned freshness window', () => {
    const { ctx, state } = makeCtx();

    applyRoutingSnapshot(snapshot(), ctx);

    expect(state.concurrency).toEqual(aggregates.by_model_user);
    expect(state.instanceStateStaleMs).toBe(30_000);
  });

  it('disarms the delta gate, so a late snapshot still unsticks the page', () => {
    const { ctx, state } = makeCtx();
    expect(state.awaitingSnapshot).toBe(true);

    applyRoutingSnapshot(snapshot(), ctx);

    expect(state.awaitingSnapshot).toBe(false);
  });

  it('keeps the current freshness window when the payload omits it', () => {
    const { ctx, state } = makeCtx();
    state.instanceStateStaleMs = 45_000;

    applyRoutingSnapshot(snapshot({ instance_state_stale_after_s: undefined }), ctx);

    expect(state.instanceStateStaleMs).toBe(45_000);
  });
});

describe('applyRoutingSnapshot ordering and partial payloads', () => {
  it('does not resurrect a request the client already saw finish', () => {
    const { ctx, state } = makeCtx();
    state.requests = new Map([['r1', { request_id: 'r1', status: 'success', timestamp: 't' }]]);

    // The snapshot was built before r1's success event landed.
    applyRoutingSnapshot(snapshot(), ctx);

    expect(state.requests.has('r1')).toBe(false);
  });

  it('keeps a request that started after the snapshot was stamped', () => {
    const { ctx, state } = makeCtx();
    // request_start landed while the server was scanning the registry for this
    // snapshot: the request postdates the stamp, so the payload cannot have
    // seen it. Wiping it here would blank the request from the ticker and the
    // graph until its next event.
    state.requests = new Map([
      ['r-late', { request_id: 'r-late', status: 'pending', timestamp: '2026-12-07T10:00:05Z' }],
    ]);

    applyRoutingSnapshot(snapshot(), ctx);

    expect(state.requests.get('r-late')).toMatchObject({ request_id: 'r-late', status: 'pending' });
  });

  it('drops a request older than the stamp that the server no longer reports', () => {
    const { ctx, state } = makeCtx();
    // Older than generated_at, so the scan did cover it: the server dropping it
    // is the newer truth and the client copy is a ghost.
    state.requests = new Map([
      ['r-old', { request_id: 'r-old', status: 'processing', timestamp: '2026-12-07T09:59:59Z' }],
    ]);

    applyRoutingSnapshot(snapshot(), ctx);

    expect(state.requests.has('r-old')).toBe(false);
  });

  it('keeps the endpoint column when the server could not read it', () => {
    const { ctx, state } = makeCtx();
    state.endpoints = [{ id: 'ep1', name: 'prod' }] as never[];

    applyRoutingSnapshot(snapshot({ endpoints: null }), ctx);

    expect(state.endpoints).toHaveLength(1);
  });

  it('keeps an instance state the client received after the snapshot was stamped', () => {
    const { ctx, state } = makeCtx();
    // The host's idle delta landed after the server stamped this snapshot but
    // before its instance-state read: the payload still carries the older busy
    // state, and serving it would show a busy instance until the next tick.
    state.instanceStates = new Map([
      [
        'h1:i1',
        {
          busy: false,
          active_slots: 0,
          reported_at: '2026-12-07T10:00:05Z',
          received_at: Date.now(),
        },
      ],
    ]);

    applyRoutingSnapshot(
      snapshot({
        instance_states: [
          {
            host_id: 'h1',
            instance_id: 'i1',
            timestamp: '2026-12-07T10:00:00Z',
            data: { busy: true, active_slots: 1 },
          },
        ],
      }),
      ctx,
    );

    expect(state.instanceStates.get('h1:i1')).toMatchObject({ busy: false, active_slots: 0 });
  });

  it('replaces an instance state the client holds from before the snapshot stamp', () => {
    const { ctx, state } = makeCtx();
    state.instanceStates = new Map([
      ['h1:i1', { busy: false, active_slots: 0, reported_at: '2026-12-07T09:59:50Z', received_at: Date.now() }],
    ]);

    applyRoutingSnapshot(
      snapshot({
        instance_states: [
          {
            host_id: 'h1',
            instance_id: 'i1',
            timestamp: '2026-12-07T10:00:00Z',
            data: { busy: true, active_slots: 1 },
          },
        ],
      }),
      ctx,
    );

    expect(state.instanceStates.get('h1:i1')).toMatchObject({ busy: true, active_slots: 1 });
  });

  it('keeps the payload copy when the entry itself is newer than the client copy', () => {
    const { ctx, state } = makeCtx();
    // The instance-state read ran after the stamp and saw a report from 10:00:03;
    // the client still holds the earlier one, so the payload is the newer truth
    // even though the client's copy is newer than generated_at.
    state.instanceStates = new Map([
      ['h1:i1', { busy: true, active_slots: 1, reported_at: '2026-12-07T10:00:01Z', received_at: Date.now() }],
    ]);

    applyRoutingSnapshot(
      snapshot({
        instance_states: [
          {
            host_id: 'h1',
            instance_id: 'i1',
            timestamp: '2026-12-07T10:00:03Z',
            data: { busy: false, active_slots: 0 },
          },
        ],
      }),
      ctx,
    );

    expect(state.instanceStates.get('h1:i1')).toMatchObject({ busy: false, active_slots: 0 });
  });

  it('does not revert a request the client saw routed back to queued', () => {
    const { ctx, state } = makeCtx();
    // request_routed landed after the stamp; the payload was scanned before it,
    // so its copy of r1 still says queued and carries no host.
    state.requests = new Map([
      [
        'r1',
        {
          request_id: 'r1',
          status: 'processing',
          resolved_model: 'qwen-7b',
          host_id: 'h1',
          host_name: 'box-a',
          instance_id: 'i1',
          timestamp: '2026-12-07T10:00:00Z',
        },
      ],
    ]);

    applyRoutingSnapshot(
      snapshot({
        active_requests: [
          {
            request_id: 'r1',
            model: 'qwen-7b',
            status: 'queued',
            timestamp: '2026-12-07T10:00:00Z',
          },
        ],
      }),
      ctx,
    );

    expect(state.requests.get('r1')).toMatchObject({
      status: 'processing',
      host_id: 'h1',
      instance_id: 'i1',
      host_name: 'box-a',
    });
  });

  it('lets the snapshot route a request the client still has queued', () => {
    const { ctx, state } = makeCtx();
    state.requests = new Map([['r1', { request_id: 'r1', status: 'pending', timestamp: '2026-12-07T10:00:00Z' }]]);

    applyRoutingSnapshot(
      snapshot({
        active_requests: [
          {
            request_id: 'r1',
            model: 'qwen-7b',
            host_id: 'h1',
            instance_id: 'i1',
            status: 'processing',
            timestamp: '2026-12-07T10:00:00Z',
          },
        ],
      }),
      ctx,
    );

    expect(state.requests.get('r1')).toMatchObject({ status: 'processing', host_id: 'h1' });
  });
});

describe('handleRoutingConcurrency', () => {
  it('applies the absolute counts the server sent', () => {
    const { ctx, state } = makeCtx();
    const counts = { 'qwen-7b': [{ api_key_id: 'k1', api_key_name: 'team-alpha', count: 3 }] };

    handleRoutingConcurrency({ type: 'routing_concurrency', data: { by_model_user: counts } }, ctx);

    expect(state.concurrency).toEqual(counts);
  });

  it('ignores a malformed payload instead of wiping the counts', () => {
    const { ctx, state } = makeCtx();
    const counts = { 'qwen-7b': [{ api_key_id: 'k1', api_key_name: 'team-alpha', count: 3 }] };
    state.concurrency = counts;

    handleRoutingConcurrency({ type: 'routing_concurrency', data: {} }, ctx);

    expect(state.concurrency).toEqual(counts);
  });

  it('ignores a payload a newer scan has already overtaken', () => {
    const { ctx, state } = makeCtx();
    // Two debounced scans racing on the wire: the delayed one is older, and
    // applying it in arrival order would show a stale `name xN` until the next
    // event or snapshot.
    const newer = { 'qwen-7b': [{ api_key_id: 'k1', api_key_name: 'team-alpha', count: 5 }] };
    const older = { 'qwen-7b': [{ api_key_id: 'k1', api_key_name: 'team-alpha', count: 2 }] };

    handleRoutingConcurrency(
      { type: 'routing_concurrency', data: { generated_at: '2026-12-07T10:00:05Z', by_model_user: newer } },
      ctx,
    );
    handleRoutingConcurrency(
      { type: 'routing_concurrency', data: { generated_at: '2026-12-07T10:00:01Z', by_model_user: older } },
      ctx,
    );

    expect(state.concurrency).toEqual(newer);
  });

  it('does not let a snapshot older than the last applied event overwrite the counts', () => {
    const { ctx, state } = makeCtx();
    const counts = { 'qwen-7b': [{ api_key_id: 'k1', api_key_name: 'team-alpha', count: 5 }] };

    handleRoutingConcurrency(
      { type: 'routing_concurrency', data: { generated_at: '2026-12-07T10:00:10Z', by_model_user: counts } },
      ctx,
    );
    // Snapshot stamped at 10:00:00, carrying the count from its older read.
    applyRoutingSnapshot(snapshot(), ctx);

    expect(state.concurrency).toEqual(counts);
  });

  it('applies the counts of a snapshot newer than the last applied event', () => {
    const { ctx, state } = makeCtx();
    const counts = { 'qwen-7b': [{ api_key_id: 'k1', api_key_name: 'team-alpha', count: 5 }] };

    handleRoutingConcurrency(
      { type: 'routing_concurrency', data: { generated_at: '2026-12-07T10:00:05Z', by_model_user: counts } },
      ctx,
    );
    applyRoutingSnapshot(snapshot({ generated_at: '2026-12-07T10:00:10Z' }), ctx);

    expect(state.concurrency).toEqual(aggregates.by_model_user);
  });
});
