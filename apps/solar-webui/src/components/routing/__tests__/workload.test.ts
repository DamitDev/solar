import { describe, expect, it } from 'vitest';
import {
  apiKeyLabel,
  buildCells,
  isCurrentState,
  isActiveRequest,
  loadFraction,
  modelUsers,
  phaseLabel,
  snapshotRequests,
  summarizeFlow,
  tickerRequests,
  type InstanceCell,
} from '../workload';
import { HostWithInstances, Instance, RoutingState, RoutingStateAggregates } from '@/api/types';
import { InstanceStateData, RequestState } from '@/hooks/eventStream/useEventStream';

function instance(id: string, alias: string, model = 'qwen3.6:35b', status: Instance['status'] = 'running') {
  return {
    id,
    status,
    retry_count: 0,
    created_at: '2026-08-13T10:00:00Z',
    config: { backend_type: 'llamacpp', alias, model, host: 'h' },
  } as unknown as Instance;
}

function host(id: string, name: string, instances: Instance[], status: HostWithInstances['status'] = 'online') {
  return {
    id,
    name,
    url: `http://${name}:8001`,
    api_key: 'k',
    status,
    created_at: '2026-08-13T10:00:00Z',
    instances,
  } as HostWithInstances;
}

function request(overrides: Partial<RequestState> = {}): RequestState {
  return {
    request_id: Math.random().toString(36).slice(2),
    status: 'processing',
    timestamp: '2026-08-13T12:00:00Z',
    ...overrides,
  };
}

const noState = () => null;

const emptyAggregates = (over: Partial<RoutingStateAggregates> = {}): RoutingStateAggregates => ({
  by_instance: {},
  by_host: {},
  by_model: {},
  by_endpoint: {},
  queued: 0,
  processing: 0,
  errored: 0,
  ...over,
});

describe('isActiveRequest', () => {
  it.each([
    ['pending', true],
    ['routed', true],
    ['processing', true],
    ['success', false],
    ['error', false],
  ] as const)('treats %s as active=%s', (status, expected) => {
    expect(isActiveRequest(request({ status }))).toBe(expected);
  });

  it('ignores a request already fading out', () => {
    expect(isActiveRequest(request({ status: 'processing', removing: true }))).toBe(false);
  });
});

describe('buildCells', () => {
  const hosts = [
    host('h2', 'beta', [instance('i3', 'solver-v4:9b', 'solver-v4:9b')]),
    host('h1', 'alpha', [instance('i1', 'qwen-a'), instance('i2', 'solver-v4:9b', 'solver-v4:9b')]),
  ];

  it('sorts by alias then host, regardless of API order', () => {
    const cells = buildCells({ hosts, getInstanceState: noState, aggregates: emptyAggregates() });

    expect(cells.map((c) => [c.alias, c.hostName])).toEqual([
      ['qwen-a', 'alpha'],
      ['solver-v4:9b', 'alpha'],
      ['solver-v4:9b', 'beta'],
    ]);
  });

  it('keeps the alias and the underlying model apart', () => {
    const cells = buildCells({
      hosts: [host('h1', 'alpha', [instance('i1', 'fast-chat', 'qwen3.6:35b')])],
      getInstanceState: noState,
      aggregates: emptyAggregates(),
    });

    expect(cells[0]).toMatchObject({ alias: 'fast-chat', model: 'qwen3.6:35b' });
  });

  it('attaches in-flight counts from the aggregates to the instance', () => {
    const cells = buildCells({
      hosts,
      getInstanceState: noState,
      aggregates: emptyAggregates({ by_instance: { 'h1:i1': 2 } }),
    });

    expect(cells.find((c) => c.instanceId === 'i1')!.inFlight).toBe(2);
    expect(cells.find((c) => c.instanceId === 'i3')!.inFlight).toBe(0);
  });

  it('carries live instance state through', () => {
    const cells = buildCells({
      hosts: [host('h1', 'alpha', [instance('i1', 'a')])],
      getInstanceState: () => ({ busy: true, active_slots: 2 }) as InstanceStateData,
      aggregates: emptyAggregates(),
    });

    expect(cells[0].state).toMatchObject({ busy: true, active_slots: 2 });
  });

  it('can hide everything that is not running', () => {
    const cells = buildCells({
      hosts: [host('h1', 'alpha', [instance('i1', 'a'), instance('i2', 'b', 'm', 'stopped')])],
      getInstanceState: noState,
      aggregates: emptyAggregates(),
      runningOnly: true,
    });

    expect(cells.map((c) => c.alias)).toEqual(['a']);
  });

  it('searches across alias, model and host name', () => {
    const search = (q: string) =>
      buildCells({ hosts, getInstanceState: noState, aggregates: emptyAggregates(), search: q }).map((c) => c.alias);

    expect(search('qwen')).toEqual(['qwen-a']);
    expect(search('beta')).toEqual(['solver-v4:9b']);
    expect(search('solver alpha')).toEqual(['solver-v4:9b']);
  });

  it('handles a host reporting no instances', () => {
    expect(
      buildCells({ hosts: [host('h1', 'a', [])], getInstanceState: noState, aggregates: emptyAggregates() }),
    ).toEqual([]);
  });

  it('falls back to the instance id when config carries no name', () => {
    const bare = { id: 'i7', status: 'running', retry_count: 0, created_at: '', config: {} } as unknown as Instance;
    const cells = buildCells({
      hosts: [host('h1', 'alpha', [bare])],
      getInstanceState: noState,
      aggregates: emptyAggregates(),
    });

    expect(cells[0].alias).toBe('i7');
  });
});

describe('buildCells snapshot aggregates', () => {
  const hosts = [
    host('h1', 'alpha', [instance('i1', 'chat', 'qwen3.6:35b'), instance('i2', 'embed', 'iris:110m')]),
    host('h2', 'beta', [instance('i3', 'chat', 'qwen3.6:35b')]),
  ];
  const aggregates: RoutingStateAggregates = {
    by_instance: { 'h1:i1': 2, 'h1:i2': 0, 'h2:i3': 5 },
    by_host: { h1: 2, h2: 5 },
    by_model: { chat: 7, embed: 0 },
    by_endpoint: {},
    queued: 1,
    processing: 6,
    errored: 0,
  };

  it('reads per-cell in-flight load from the aggregates, not the request Map', () => {
    // The request Map is deliberately empty/stale here; the aggregates win.
    const cells = buildCells({ hosts, getInstanceState: noState, aggregates });

    expect(cells.find((c) => c.instanceId === 'i1')!.inFlight).toBe(2);
    expect(cells.find((c) => c.instanceId === 'i3')!.inFlight).toBe(5);
  });
});

describe('summarizeFlow snapshot aggregates', () => {
  const hosts = [host('h1', 'alpha', [instance('i1', 'a')], 'online')];

  it('uses the server totals instead of tallying the client Map', () => {
    const totals = summarizeFlow(hosts, 2, {
      by_instance: {},
      by_host: {},
      by_model: {},
      by_endpoint: {},
      queued: 3,
      processing: 4,
      errored: 1,
    });

    expect(totals).toMatchObject({ pending: 3, processing: 4, endpoints: 2 });
  });

  it('still counts hosts and instances fleet-wide alongside aggregate totals', () => {
    const totals = summarizeFlow(hosts, 0, {
      by_instance: {},
      by_host: {},
      by_model: {},
      by_endpoint: {},
      queued: 0,
      processing: 0,
      errored: 0,
    });

    expect(totals).toMatchObject({ hostsOnline: 1, hostsTotal: 1, instancesRunning: 1, instancesTotal: 1 });
  });
});

describe('summarizeFlow', () => {
  const hosts = [
    host('h1', 'alpha', [instance('i1', 'a'), instance('i2', 'b', 'm', 'stopped')]),
    host('h2', 'beta', [instance('i3', 'c')], 'offline'),
  ];

  it('separates pending from processing', () => {
    const totals = summarizeFlow(hosts, 3, {
      by_instance: {},
      by_host: {},
      by_model: {},
      by_endpoint: {},
      queued: 1,
      processing: 2,
      errored: 1,
    });

    expect(totals).toMatchObject({ pending: 1, processing: 2, endpoints: 3 });
  });

  it('counts hosts and instances against their totals', () => {
    const totals = summarizeFlow(hosts, 0, {
      by_instance: {},
      by_host: {},
      by_model: {},
      by_endpoint: {},
      queued: 0,
      processing: 0,
      errored: 0,
    });

    expect(totals).toMatchObject({
      hostsOnline: 1,
      hostsTotal: 2,
      instancesRunning: 2,
      instancesTotal: 3,
    });
  });
});

describe('tickerRequests', () => {
  it('lists only live work, newest first', () => {
    const items = tickerRequests([
      request({ request_id: 'old', timestamp: '2026-08-13T11:00:00Z' }),
      request({ request_id: 'new', timestamp: '2026-08-13T12:00:00Z' }),
      request({ request_id: 'failed', status: 'error', timestamp: '2026-08-13T11:30:00Z' }),
      request({ request_id: 'done', status: 'success', timestamp: '2026-08-13T12:30:00Z' }),
    ]);

    // Failures belong to /gateway; finished work is not in flight.
    expect(items.map((r) => r.request_id)).toEqual(['new', 'old']);
  });

  it('caps the list', () => {
    const many = Array.from({ length: 100 }, (_, i) =>
      request({ request_id: `r${i}`, timestamp: `2026-08-13T12:00:${String(i % 60).padStart(2, '0')}Z` }),
    );

    expect(tickerRequests(many, 10)).toHaveLength(10);
  });
});

describe('apiKeyLabel', () => {
  it('prefers the key name, then the id, then the management label', () => {
    expect(apiKeyLabel('k1', 'team-alpha')).toBe('team-alpha');
    expect(apiKeyLabel('1234567890', null)).toBe('12345678');
    // Management traffic has no key at all; an empty name would read as a bug.
    expect(apiKeyLabel(null, null)).toBe('management key');
  });

  it('does not call an unreported identity management traffic', () => {
    // Absent means the control plane never sent it (older server, mixed-version
    // rollout). Labelling that "management key" states the opposite of the truth.
    expect(apiKeyLabel(undefined, undefined)).toBe('unknown key');
  });
});

describe('modelUsers', () => {
  it('reads the server aggregate for one model and tolerates its absence', () => {
    const counts = { 'qwen-7b': [{ api_key_id: 'k1', api_key_name: 'alpha', count: 3 }] };
    expect(modelUsers(counts, 'qwen-7b')).toEqual(counts['qwen-7b']);
    expect(modelUsers(counts, 'unknown')).toEqual([]);
    expect(modelUsers(undefined, 'qwen-7b')).toEqual([]);
  });
});

describe('snapshotRequests', () => {
  it('keeps a null identity null so management traffic is not relabelled', () => {
    const snapshot = {
      schema_version: 2,
      generated_at: '2026-12-14T10:00:00Z',
      instance_states: [],
      endpoints: [],
      active_requests: [
        {
          request_id: 'r1',
          status: 'processing' as const,
          api_key_id: null,
          api_key_name: null,
        },
      ],
    } as RoutingState;

    const mapped = snapshotRequests(snapshot).get('r1')!;

    // The WS snapshot handler keeps null as null; the REST fallback must agree,
    // or the same request flips from "management key" to "unknown key" on a
    // reconnect.
    expect(mapped.api_key_id).toBeNull();
    expect(mapped.api_key_name).toBeNull();
    expect(apiKeyLabel(mapped.api_key_id, mapped.api_key_name)).toBe('management key');
  });
});

describe('loadFraction', () => {
  const cell = (over: Partial<InstanceCell> = {}): InstanceCell => ({
    key: 'h:i',
    instanceId: 'i',
    hostId: 'h',
    hostName: 'alpha',
    hostStatus: 'online',
    alias: 'a',
    model: 'm',
    category: 'generation',
    status: 'running',
    inFlight: 0,
    state: null,
    ...over,
  });

  it('is zero for an idle instance', () => {
    expect(loadFraction(cell())).toBe(0);
  });

  it('is zero for an instance that is not running, whatever it reports', () => {
    expect(loadFraction(cell({ status: 'stopped', inFlight: 3 }))).toBe(0);
  });

  it('shows a sliver for busy-with-no-slot-count, so the cell is not blank', () => {
    expect(loadFraction(cell({ state: { busy: true, active_slots: 0 } as InstanceStateData }))).toBeCloseTo(0.15);
  });

  it('grows with load and saturates at full', () => {
    expect(loadFraction(cell({ inFlight: 2 }))).toBeCloseTo(0.5);
    expect(loadFraction(cell({ inFlight: 9 }))).toBe(1);
  });

  it('takes whichever of slots or in-flight is higher', () => {
    const slots = { busy: true, active_slots: 4 } as InstanceStateData;
    expect(loadFraction(cell({ inFlight: 1, state: slots }))).toBe(1);
  });
});

describe('isCurrentState', () => {
  it('ages out states the fleet stopped reporting, using the server window', () => {
    const now = Date.now();
    expect(isCurrentState({ busy: true, active_slots: 1, received_at: now - 1000 }, now)).toBe(true);
    expect(isCurrentState({ busy: true, active_slots: 1, received_at: now - 61_000 }, now)).toBe(false);
    // The window is a parameter now: the server advertises it per snapshot.
    expect(isCurrentState({ busy: true, active_slots: 1, received_at: now - 61_000 }, now, 120_000)).toBe(true);
  });

  it('ages from the reported timestamp, not from when the snapshot arrived', () => {
    const now = Date.now();
    // Arrived a second ago, but the fleet reported it two minutes ago: stale.
    const state = {
      busy: true,
      active_slots: 1,
      reported_at: new Date(now - 120_000).toISOString(),
      received_at: now - 1_000,
    };
    expect(isCurrentState(state, now, 60_000)).toBe(false);
  });

  it('trusts states without a receipt stamp (snapshot-seeded)', () => {
    expect(isCurrentState({ busy: true, active_slots: 1 })).toBe(true);
    expect(isCurrentState(null)).toBe(true);
  });
});

describe('phaseLabel', () => {
  const base: InstanceCell = {
    key: 'h:i',
    instanceId: 'i',
    hostId: 'h',
    hostName: 'alpha',
    hostStatus: 'online',
    alias: 'a',
    model: 'm',
    category: 'generation',
    status: 'running',
    inFlight: 0,
    state: null,
  };

  it('reports prefill as a percentage', () => {
    const state = { busy: true, active_slots: 1, phase: 'prefill', prefill_progress: 0.42 } as InstanceStateData;
    expect(phaseLabel({ ...base, state })).toBe('prefill 42%');
  });

  it('reports decode as tokens per second', () => {
    const state = { busy: true, active_slots: 1, phase: 'decode', decode_tps: 63.7 } as InstanceStateData;
    expect(phaseLabel({ ...base, state })).toBe('64 tok/s');
  });

  it('does not report a dead throughput for an idle instance', () => {
    // Hosts keep the last engine stats window's decode_tps in the state they
    // report when the queue drains; the label must show the phase, not tok/s.
    const state = { busy: false, active_slots: 0, phase: 'idle', decode_tps: 457.23 } as InstanceStateData;
    expect(phaseLabel({ ...base, state })).toBe('idle');
  });

  it('falls back to the raw phase, then to busy', () => {
    expect(phaseLabel({ ...base, state: { busy: true, active_slots: 1, phase: 'loading' } as InstanceStateData })).toBe(
      'loading',
    );
    expect(phaseLabel({ ...base, state: { busy: true, active_slots: 1 } as InstanceStateData })).toBe('busy');
  });

  it('says nothing for an idle or stopped instance', () => {
    expect(phaseLabel({ ...base, state: { busy: false, active_slots: 0 } as InstanceStateData })).toBeNull();
    expect(
      phaseLabel({ ...base, status: 'stopped', state: { busy: true, active_slots: 1 } as InstanceStateData }),
    ).toBeNull();
  });
});
