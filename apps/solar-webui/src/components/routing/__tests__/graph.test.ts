import { describe, expect, it } from 'vitest';
import {
  GATEWAY_NODE_ID,
  MAX_HOSTS_PER_MODEL,
  ModelNodeData,
  aliasOfRequest,
  buildFlowGraph,
  endpointNodeId,
  hostNodeId,
  modelNodeId,
  overflowNodeId,
  traceRequest,
  traceThrough,
} from '../graph';
import { HostWithInstances, Instance, RoutingStateAggregates } from '@/api/types';
import { InstanceStateData, RequestState } from '@/hooks/eventStream/useEventStream';

function instance(id: string, alias: string, model = alias, status: Instance['status'] = 'running') {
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

// chat runs on both hosts, embed only on alpha.
const hosts = [
  host('h1', 'alpha', [instance('i1', 'chat', 'qwen3.6:35b'), instance('i2', 'embed', 'iris:110m')]),
  host('h2', 'beta', [instance('i3', 'chat', 'qwen3.6:35b')]),
];

const endpoints = [
  { id: 'e1', name: 'prod' },
  { id: 'e2', name: 'dev' },
];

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

const build = (overrides: Partial<Parameters<typeof buildFlowGraph>[0]> = {}) =>
  buildFlowGraph({
    hosts,
    endpoints,
    getInstanceState: noState,
    aggregates: emptyAggregates(),
    ...overrides,
  });

const kindCounts = (graph: ReturnType<typeof build>) =>
  graph.nodes.reduce<Record<string, number>>((acc, node) => {
    acc[node.kind] = (acc[node.kind] ?? 0) + 1;
    return acc;
  }, {});

const modelData = (graph: ReturnType<typeof build>, alias: string) =>
  graph.nodes.find((node) => node.id === modelNodeId(alias))!.data as ModelNodeData;

describe('buildFlowGraph', () => {
  it('draws endpoints, the gateway and one node per model', () => {
    expect(kindCounts(build())).toEqual({ endpoint: 2, gateway: 1, model: 2 });
  });

  it('leaves the hosts out until a model is opened', () => {
    // 50 hosts across a few models is a hairball; the whole point of the
    // collapsed default is that the picture never contains every pairing.
    expect(kindCounts(build({ expanded: new Set(['chat']) }))).toEqual({
      endpoint: 2,
      gateway: 1,
      model: 2,
      host: 2,
    });
  });

  it('fans an opened model out to exactly its own hosts', () => {
    const graph = build({ expanded: new Set(['embed']) });

    expect(graph.nodes.filter((node) => node.kind === 'host').map((node) => node.id)).toEqual([
      hostNodeId('embed', 'h1'),
    ]);
  });

  it('chains endpoint to gateway to model to host', () => {
    const ids = build({ expanded: new Set(['chat']) }).edges.map((edge) => edge.id);

    expect(ids).toContain(`${endpointNodeId('e1')}->${GATEWAY_NODE_ID}`);
    expect(ids).toContain(`${GATEWAY_NODE_ID}->${modelNodeId('chat')}`);
    expect(ids).toContain(`${modelNodeId('chat')}->${hostNodeId('chat', 'h2')}`);
  });

  it('opens every model when asked', () => {
    expect(kindCounts(build({ expandAll: true }))).toMatchObject({ host: 3 });
  });

  it('sorts models by alias and hosts by name', () => {
    expect(build().aliases).toEqual(['chat', 'embed']);
    expect(
      build({ expanded: new Set(['chat']) })
        .nodes.filter((node) => node.kind === 'host')
        .map((node) => (node.data as { hostName: string }).hostName),
    ).toEqual(['alpha', 'beta']);
  });

  it('summarises a model over the hosts serving it', () => {
    expect(modelData(build(), 'chat')).toMatchObject({
      alias: 'chat',
      model: 'qwen3.6:35b',
      hosts: 2,
      instances: 2,
      running: 2,
    });
  });

  it('drops the underlying model when the alias already says it', () => {
    const graph = buildFlowGraph({
      hosts: [host('h1', 'alpha', [instance('i1', 'qwen3.6:35b')])],
      endpoints,
      getInstanceState: noState,
      aggregates: emptyAggregates(),
    });

    expect(modelData(graph, 'qwen3.6:35b').model).toBeNull();
  });

  it('gives every node the size the layout will reserve for it', () => {
    expect(build({ expandAll: true }).nodes.every((node) => node.width > 0 && node.height > 0)).toBe(true);
  });

  it('keeps the node count flat as load arrives, and moves it onto the edges', () => {
    const idle = build({ expanded: new Set(['chat']) });
    const busy = build({
      expanded: new Set(['chat']),
      aggregates: emptyAggregates({
        by_instance: { 'h1:i1': 2, 'h2:i3': 1 },
        by_host: { h1: 2, h2: 1 },
        by_model: { chat: 3 },
        by_endpoint: { e1: 2, e2: 1 },
        queued: 0,
        processing: 3,
        errored: 0,
      }),
    });

    expect(busy.nodes).toHaveLength(idle.nodes.length);
    expect(busy.edges).toHaveLength(idle.edges.length);

    expect(busy.edges.find((edge) => edge.target === hostNodeId('chat', 'h1'))!.inFlight).toBe(2);
    expect(busy.edges.find((edge) => edge.source === endpointNodeId('e1'))!.inFlight).toBe(2);
    expect(busy.edges.find((edge) => edge.target === modelNodeId('chat'))!.inFlight).toBe(3);
  });

  it('places a queued request on its model and reports the gateway totals', () => {
    const graph = build({
      aggregates: emptyAggregates({ by_instance: {}, by_host: {}, by_model: { chat: 1 }, by_endpoint: {}, queued: 1 }),
    });

    expect(graph.nodes.find((node) => node.id === GATEWAY_NODE_ID)!.data).toMatchObject({ queued: 1, processing: 0 });
    expect(graph.edges.find((edge) => edge.target === modelNodeId('chat'))!.inFlight).toBe(1);
  });

  it('leaves failures out of the graph entirely: /gateway owns that surface', () => {
    const graph = build({
      expanded: new Set(['chat']),
    });

    const edge = graph.edges.find((candidate) => candidate.target === hostNodeId('chat', 'h1'))!;
    // An error request carries no load and paints nothing red: the hop reads as
    // the idle/ready hop it is, and /gateway keeps the failure.
    expect(edge.inFlight).toBe(0);
    expect(edge.tone).not.toBe('error');
  });

  it('separates a model with no running instance from one that is simply quiet', () => {
    const graph = buildFlowGraph({
      hosts: [host('h1', 'alpha', [instance('i1', 'chat'), instance('i2', 'dead', 'dead', 'failed')])],
      endpoints,
      getInstanceState: noState,
      aggregates: emptyAggregates(),
    });

    expect(graph.edges.find((edge) => edge.target === modelNodeId('chat'))!.tone).toBe('ready');
    expect(graph.edges.find((edge) => edge.target === modelNodeId('dead'))!.tone).toBe('idle');
  });

  it('collapses several instances of one model on one host into a single hop', () => {
    const graph = buildFlowGraph({
      hosts: [host('h1', 'alpha', [instance('i1', 'chat'), instance('i2', 'chat')])],
      endpoints,
      getInstanceState: noState,
      aggregates: emptyAggregates(),
      expandAll: true,
    });

    expect(graph.nodes.filter((node) => node.kind === 'host')).toHaveLength(1);
    expect(graph.edges.find((edge) => edge.target === hostNodeId('chat', 'h1'))!.multiplicity).toBe(2);
  });

  it('reports the worst instance status on the host, so a failure is visible', () => {
    const graph = buildFlowGraph({
      hosts: [host('h1', 'alpha', [instance('i1', 'chat'), instance('i2', 'chat', 'chat', 'failed')])],
      endpoints,
      getInstanceState: noState,
      aggregates: emptyAggregates(),
      expandAll: true,
    });

    expect(graph.nodes.find((node) => node.kind === 'host')!.data).toMatchObject({ status: 'failed', running: 1 });
  });

  it('prefers a busy instance when reporting host state', () => {
    const graph = buildFlowGraph({
      hosts: [host('h1', 'alpha', [instance('i1', 'chat'), instance('i2', 'chat')])],
      endpoints,
      getInstanceState: (_h, id) => ({ busy: id === 'i2', decode_tps: id === 'i2' ? 30 : 0 }) as InstanceStateData,
      aggregates: emptyAggregates(),
      expandAll: true,
    });

    expect(graph.nodes.find((node) => node.kind === 'host')!.data).toMatchObject({
      state: { busy: true, decode_tps: 30 },
    });
  });

  it('drops models that filtering emptied', () => {
    const graph = build({ search: 'embed' });

    expect(graph.aliases).toEqual(['embed']);
    expect(graph.instanceCount).toBe(1);
  });
});

describe('buildFlowGraph snapshot aggregates', () => {
  // chat on h1/i1, h2/i3; embed on h1/i2. Load told by the server aggregates,
  // independent of the (stale/empty) client request Map.
  const aggregates: RoutingStateAggregates = {
    by_instance: { 'h1:i1': 2, 'h1:i2': 0, 'h2:i3': 3 },
    by_host: { h1: 2, h2: 3 },
    by_model: { chat: 5, embed: 0 },
    by_endpoint: { e1: 3, e2: 2 },
    queued: 1,
    processing: 4,
    errored: 1,
  };

  it('weights the hops and gateway from the aggregates', () => {
    const graph = buildFlowGraph({
      hosts,
      endpoints,
      getInstanceState: noState,
      aggregates,
      expanded: new Set(['chat']),
    });

    expect(graph.edges.find((edge) => edge.source === endpointNodeId('e1'))!.inFlight).toBe(3);
    expect(graph.edges.find((edge) => edge.target === modelNodeId('chat'))!.inFlight).toBe(5);
    expect(graph.edges.find((edge) => edge.target === hostNodeId('chat', 'h1'))!.inFlight).toBe(2);
    expect(graph.edges.find((edge) => edge.target === hostNodeId('chat', 'h2'))!.inFlight).toBe(3);
    expect(graph.nodes.find((node) => node.id === GATEWAY_NODE_ID)!.data).toMatchObject({
      queued: 1,
      processing: 4,
    });
  });

  it('paints a hop the aggregates report as busy with the active tone', () => {
    const graph = buildFlowGraph({
      hosts,
      endpoints,
      getInstanceState: noState,
      aggregates,
      expanded: new Set(['chat']),
    });

    const edge = graph.edges.find((candidate) => candidate.target === hostNodeId('chat', 'h1'))!;
    expect(edge).toMatchObject({ inFlight: 2, tone: 'active' });
  });

  it('renders per-user concurrency on the model node', () => {
    const graph = buildFlowGraph({
      hosts,
      endpoints,
      getInstanceState: noState,
      aggregates,
      concurrency: {
        chat: [
          { api_key_id: 'k1', api_key_name: 'team-alpha', count: 2 },
          { api_key_id: null, api_key_name: null, count: 1 },
        ],
      },
    });

    expect(graph.nodes.find((node) => node.id === modelNodeId('chat'))!.data).toMatchObject({
      users: [
        { api_key_id: 'k1', label: 'team-alpha', count: 2 },
        { api_key_id: null, label: 'management key', count: 1 },
      ],
    });
    // A model with no per-user counts renders no user chips at all.
    expect(graph.nodes.find((node) => node.id === modelNodeId('embed'))!.data).toMatchObject({ users: [] });
  });
});

describe('buildFlowGraph fan-out cap', () => {
  const wide = Array.from({ length: 30 }, (_, i) =>
    host(`h${i}`, `host${String(i).padStart(2, '0')}`, [instance(`i${i}`, 'chat')]),
  );

  const buildWide = (overrides: Partial<Parameters<typeof buildFlowGraph>[0]> = {}) =>
    buildFlowGraph({
      hosts: wide,
      endpoints,
      getInstanceState: noState,
      aggregates: emptyAggregates(),
      expandAll: true,
      ...overrides,
    });

  it('draws a capped number of hosts and rolls the rest into one node', () => {
    const graph = buildWide();

    expect(graph.nodes.filter((node) => node.kind === 'host')).toHaveLength(MAX_HOSTS_PER_MODEL);
    expect(graph.nodes.find((node) => node.id === overflowNodeId('chat'))!.data).toMatchObject({
      hosts: 30 - MAX_HOSTS_PER_MODEL,
      running: 30 - MAX_HOSTS_PER_MODEL,
    });
  });

  it('does not roll up a fan-out that already fits', () => {
    expect(build({ expandAll: true }).nodes.some((node) => node.kind === 'overflow')).toBe(false);
  });

  it('keeps the hosts that are failing or working, whatever their name', () => {
    // host29 sorts last, so it is only drawn because it is failing; host28 is
    // drawn for being under load. Both must survive the fan-out cap.
    const graph = buildWide({
      hosts: [...wide.slice(0, 29), host('h29', 'host29', [instance('i29', 'chat', 'chat', 'failed')])],
      aggregates: emptyAggregates({ by_instance: { 'h28:i28': 2 }, by_host: { h28: 2 } }),
    });
    const drawn = graph.nodes.filter((node) => node.kind === 'host').map((node) => node.id);

    expect(drawn).toContain(hostNodeId('chat', 'h29'));
    expect(drawn).toContain(hostNodeId('chat', 'h28'));
  });

  const drawnHostIds = (graph: ReturnType<typeof buildWide>) =>
    graph.nodes.filter((node) => node.kind === 'host').map((node) => node.id);

  it('does not swap a drawn host out when the load moves to another host', () => {
    // h28 is busy, so the first build gives it a box; the rest fill by name.
    const first = buildWide({
      aggregates: emptyAggregates({ by_instance: { 'h28:i28': 2 }, by_host: { h28: 2 } }),
    });
    const before = drawnHostIds(first);
    expect(before).toContain(hostNodeId('chat', 'h28'));

    // The load moves to h10, which was not drawn. Re-picking from load would
    // trade one box on screen for another, change the node-id list and make
    // useStableLayout relayout the whole block mid-traffic.
    const moved = buildWide({
      aggregates: emptyAggregates({ by_instance: { 'h10:i10': 2 }, by_host: { h10: 2 } }),
      previousHosts: first.shownHosts,
    });

    expect(drawnHostIds(moved)).toEqual(before);
    expect(drawnHostIds(moved)).not.toContain(hostNodeId('chat', 'h10'));
  });

  it('fills a freed slot when the model runs on fewer hosts', () => {
    const first = buildWide();
    const before = drawnHostIds(first);

    // h0 left the model, so its slot goes to the next host the ranking finds.
    const shrunk = buildWide({ hosts: wide.slice(1), previousHosts: first.shownHosts });
    const after = drawnHostIds(shrunk);

    expect(after).toHaveLength(MAX_HOSTS_PER_MODEL);
    expect(after).not.toContain(hostNodeId('chat', 'h0'));
    expect(after.filter((id) => !before.includes(id))).toHaveLength(1);
  });

  it('still reads alphabetically once the interesting hosts are chosen', () => {
    const names = buildWide()
      .nodes.filter((node) => node.kind === 'host')
      .map((node) => (node.data as { hostName: string }).hostName);

    expect(names).toEqual([...names].sort());
  });

  it('carries the traffic of hosts that did not fit onto the rollup', () => {
    // More busy hosts than slots, so some genuinely busy ones roll up and
    // their load has to survive the summarising.
    const busyInstances = Array.from({ length: MAX_HOSTS_PER_MODEL + 4 }, (_, i) => ({ [`h${i}:i${i}`]: 1 }));
    const by_instance = Object.assign({}, ...busyInstances);
    const by_host = Object.fromEntries(Object.keys(by_instance).map((cell) => [cell.split(':')[0], 1]));
    const graph = buildWide({ aggregates: emptyAggregates({ by_instance, by_host }) });
    const edge = graph.edges.find((candidate) => candidate.target === overflowNodeId('chat'))!;

    expect(edge).toMatchObject({ inFlight: 4, tone: 'active' });
    expect(graph.nodes.find((node) => node.id === overflowNodeId('chat'))!.data).toMatchObject({ inFlight: 4 });
  });

  it('shows every host when asked for one model only', () => {
    const graph = buildFlowGraph({
      hosts: [...wide, host('hx', 'other', [instance('ix', 'embed')])],
      endpoints,
      getInstanceState: noState,
      aggregates: emptyAggregates(),
      expandAll: true,
      showAllHosts: new Set(['chat']),
    });

    expect(graph.nodes.filter((node) => node.kind === 'host')).toHaveLength(31);
    expect(graph.nodes.some((node) => node.kind === 'overflow')).toBe(false);
  });
});

describe('buildFlowGraph non-traffic overrides', () => {
  // Ten hosts, every instance running and quiet: the production shape, where a
  // newcomer failure must still find a slot although the sticky set is full.
  const wide = Array.from({ length: 10 }, (_, i) =>
    host(`h${i}`, `host${String(i).padStart(2, '0')}`, [instance(`i${i}`, 'chat')]),
  );

  const buildWide = (overrides: Partial<Parameters<typeof buildFlowGraph>[0]> = {}) =>
    buildFlowGraph({
      hosts: wide,
      endpoints,
      getInstanceState: noState,
      aggregates: emptyAggregates(),
      expandAll: true,
      ...overrides,
    });

  const drawnHostIds = (graph: ReturnType<typeof buildWide>) =>
    graph.nodes.filter((node) => node.kind === 'host').map((node) => node.id);

  it('gives a newly failing host a slot by dropping a quiet kept host', () => {
    const first = buildWide();
    const before = drawnHostIds(first);
    expect(before).toHaveLength(MAX_HOSTS_PER_MODEL);
    expect(before).not.toContain(hostNodeId('chat', 'h9'));

    // h9 starts failing. The sticky set fills every slot, but a failure is a
    // fact about the fleet, not about load: it must not hide behind the rollup.
    // h0 carries traffic and is protected; h7 is the quiet kept host with the
    // last name, so it gives up its slot.
    const second = buildWide({
      hosts: [...wide.slice(0, 9), host('h9', 'host09', [instance('i9', 'chat', 'chat', 'failed')])],
      aggregates: emptyAggregates({ by_instance: { 'h0:i0': 2 }, by_host: { h0: 2 } }),
      previousHosts: first.shownHosts,
    });
    const after = drawnHostIds(second);

    expect(after).toHaveLength(MAX_HOSTS_PER_MODEL);
    expect(after).toContain(hostNodeId('chat', 'h9'));
    expect(after).toContain(hostNodeId('chat', 'h0'));
    expect(after).not.toContain(hostNodeId('chat', 'h7'));
  });

  it('takes the slot from the least interesting kept host first', () => {
    const first = buildWide();
    // h5 runs nothing at all; h7 is merely quiet. Neither carries traffic, but
    // the host with nothing running is the box that says the least, so it is
    // the one that gives up its slot.
    const withIdle = wide.map((h) =>
      h.id === 'h5' ? host('h5', h.name, [instance('i5', 'chat', 'chat', 'stopped')]) : h,
    );
    const second = buildWide({
      hosts: [...withIdle.slice(0, 9), host('h9', 'host09', [instance('i9', 'chat', 'chat', 'failed')])],
      previousHosts: first.shownHosts,
    });
    const after = drawnHostIds(second);

    expect(after).toContain(hostNodeId('chat', 'h9'));
    expect(after).not.toContain(hostNodeId('chat', 'h5'));
    expect(after).toContain(hostNodeId('chat', 'h7'));
  });

  it('draws the host of a traced request even when the cap hid it', () => {
    const many = Array.from({ length: 30 }, (_, i) =>
      host(`h${i}`, `host${String(i).padStart(2, '0')}`, [instance(`i${i}`, 'chat')]),
    );
    const first = buildFlowGraph({
      hosts: many,
      endpoints,
      getInstanceState: noState,
      aggregates: emptyAggregates(),
      expandAll: true,
    });
    expect(first.shownHosts.get('chat')).not.toContain('h20');

    // RoutingFlow resolves the traced request's alias with aliasOfRequest and
    // passes its host through forceHosts, so the trace's last hop exists.
    const routed = request({ endpoint_id: 'e1', host_id: 'h20', instance_id: 'i20' });
    const alias = aliasOfRequest(first, routed);
    expect(alias).toBe('chat');

    const graph = buildFlowGraph({
      hosts: many,
      endpoints,
      getInstanceState: noState,
      aggregates: emptyAggregates(),
      expandAll: true,
      previousHosts: first.shownHosts,
      forceHosts: new Map([['chat', ['h20']]]),
    });
    const trace = traceRequest(graph, routed, alias);

    expect(drawnHostIds(graph)).toContain(hostNodeId('chat', 'h20'));
    expect(trace.nodes.has(hostNodeId('chat', 'h20'))).toBe(true);
  });

  it('moves load between two running hosts without changing the drawn set', () => {
    const busyOn = (hostId: string) =>
      buildWide({
        aggregates: emptyAggregates({
          by_instance: { [`${hostId}:i${hostId.slice(1)}`]: 2 },
          by_host: { [hostId]: 2 },
        }),
      });

    const first = busyOn('h2');
    const before = drawnHostIds(first);
    expect(before).toHaveLength(MAX_HOSTS_PER_MODEL);

    // The load moves to h9, which the sticky set does not draw. Re-picking from
    // load would trade one box for another and relayout the block mid-traffic.
    const moved = buildWide({
      aggregates: emptyAggregates({ by_instance: { 'h9:i9': 2 }, by_host: { h9: 2 } }),
      previousHosts: first.shownHosts,
    });

    expect(drawnHostIds(moved)).toEqual(before);
  });
});

describe('buildFlowGraph filtering', () => {
  it('narrows to the searched model', () => {
    const graph = build({ search: 'embed' });

    expect(graph.aliases).toEqual(['embed']);
    expect(graph.instanceCount).toBe(1);
  });
});

describe('traceThrough', () => {
  it('follows a path in both directions from a host', () => {
    const graph = build({ expanded: new Set(['chat']) });
    const trace = traceThrough(graph, hostNodeId('chat', 'h1'));

    expect(trace.nodes).toContain(modelNodeId('chat'));
    expect(trace.nodes).toContain(GATEWAY_NODE_ID);
    expect(trace.nodes).toContain(endpointNodeId('e1'));
    expect(trace.nodes.has(hostNodeId('chat', 'h2'))).toBe(false);
    expect(trace.nodes.has(modelNodeId('embed'))).toBe(false);
  });

  it('expands to everything downstream when the gateway is picked', () => {
    const graph = build({ expandAll: true });

    expect(traceThrough(graph, GATEWAY_NODE_ID).nodes.size).toBe(graph.nodes.length);
  });
});

describe('traceRequest', () => {
  it('highlights only the hops one request occupies', () => {
    const graph = build({ expanded: new Set(['chat']) });
    const trace = traceRequest(graph, request({ endpoint_id: 'e2', host_id: 'h2', instance_id: 'i3' }), 'chat');

    expect([...trace.nodes].sort()).toEqual(
      [endpointNodeId('e2'), GATEWAY_NODE_ID, modelNodeId('chat'), hostNodeId('chat', 'h2')].sort(),
    );
    expect(trace.edges.size).toBe(3);
  });

  it('stops at the model while the request is still queued', () => {
    const graph = build();
    const trace = traceRequest(graph, request({ status: 'pending', endpoint_id: 'e1', model: 'chat' }), 'chat');

    expect([...trace.nodes].sort()).toEqual([endpointNodeId('e1'), GATEWAY_NODE_ID, modelNodeId('chat')].sort());
  });

  it('skips the host hop while the model is closed', () => {
    const graph = build();
    const trace = traceRequest(graph, request({ endpoint_id: 'e1', host_id: 'h1', instance_id: 'i1' }), 'chat');

    expect(trace.nodes.has(hostNodeId('chat', 'h1'))).toBe(false);
    expect(trace.nodes.has(modelNodeId('chat'))).toBe(true);
  });

  it('ignores an endpoint the graph does not know', () => {
    const graph = build();
    const trace = traceRequest(graph, request({ endpoint_id: 'gone', host_id: 'h1', instance_id: 'i1' }), 'chat');

    expect(trace.nodes.has(GATEWAY_NODE_ID)).toBe(true);
    expect([...trace.nodes].some((id) => id.startsWith('endpoint:'))).toBe(false);
  });
});

describe('aliasOfRequest', () => {
  it('resolves a routed request through the instance it landed on', () => {
    const graph = build();

    expect(aliasOfRequest(graph, request({ host_id: 'h1', instance_id: 'i2' }))).toBe('embed');
  });

  it('falls back to the model name for a request that is not routed yet', () => {
    const graph = build();

    expect(aliasOfRequest(graph, request({ status: 'pending', resolved_model: 'chat' }))).toBe('chat');
  });

  it('returns nothing for a model the fleet no longer serves', () => {
    const graph = build();

    expect(aliasOfRequest(graph, request({ model: 'retired' }))).toBeNull();
  });
});
