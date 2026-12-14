import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import solarClient from '@/api/client';
import { ApiEndpoint, HostWithInstances, Instance, RoutingState, RoutingStateAggregates } from '@/api/types';
import { InstanceStateData, RequestState } from '@/hooks/eventStream/useEventStream';

/**
 * React Flow needs a measured container, which jsdom cannot give it, so the
 * canvas is stubbed and the assertions run against the node and edge lists the
 * page hands it. Layout itself is covered in routing/__tests__/layout.test.ts.
 */
vi.mock('reactflow', () => ({
  __esModule: true,
  default: ({
    nodes,
    edges,
    onNodeClick,
  }: {
    nodes: { id: string; data: Record<string, unknown> }[];
    edges: unknown[];
    onNodeClick: (event: unknown, node: unknown) => void;
  }) => (
    <div
      data-testid="react-flow"
      data-nodes={nodes.map((node) => node.id).join(',')}
      data-busy={nodes
        .filter((node) => (node.data.state as { busy?: boolean } | null | undefined)?.busy)
        .map((node) => node.id)
        .join(',')}
      data-edges={String(edges.length)}
      data-dimmed={nodes
        .filter((node) => node.data.dimmed)
        .map((node) => node.id)
        .join(',')}
    >
      {nodes.map((node) => (
        <button key={node.id} data-testid={`node-${node.id}`} onClick={() => onNodeClick(null, node)}>
          {node.id}
        </button>
      ))}
    </div>
  ),
  Background: () => null,
  BackgroundVariant: { Dots: 'dots' },
  Controls: () => null,
  MiniMap: () => null,
  Handle: () => null,
  Position: { Left: 'left', Right: 'right' },
  MarkerType: { ArrowClosed: 'arrowclosed' },
  ReactFlowProvider: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  useReactFlow: () => ({ fitBounds: vi.fn() }),
  useStore: (selector: (state: { width: number; height: number }) => number) => selector({ width: 1000, height: 700 }),
}));
vi.mock('reactflow/dist/style.css', () => ({}));

/**
 * The page rebuilds its graph inside a memo keyed on the aging clock, so the
 * number of builds is the honest measure of how often that clock re-renders
 * the page: a test cannot watch an interval fire under fake timers any other
 * way once React batches the state writes.
 */
const graphBuilds = vi.hoisted(() => ({ count: 0 }));
vi.mock('@/components/routing/graph', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/components/routing/graph')>();
  return {
    ...actual,
    buildFlowGraph: (...args: Parameters<typeof actual.buildFlowGraph>) => {
      graphBuilds.count += 1;
      return actual.buildFlowGraph(...args);
    },
  };
});

const eventStream = {
  getInstanceState: (_hostId: string, _instanceId: string): InstanceStateData | null => null,
  endpoints: [] as ApiEndpoint[],
  isConnected: true,
  concurrency: {} as Record<string, { api_key_id: string | null; api_key_name: string | null; count: number }[]>,
  instanceStateStaleMs: 60_000,
};

const routingEvents = {
  requests: new Map<string, RequestState>(),
  aggregates: null as RoutingStateAggregates | null,
  removeRequest: vi.fn(),
  snapshotListener: null as ((snapshot: unknown) => void) | null,
  registerRoutingSnapshotHandler: (listener: (snapshot: unknown) => void) => {
    routingEvents.snapshotListener = listener;
    return () => {
      routingEvents.snapshotListener = null;
    };
  },
};

const instancesHook = {
  hosts: [] as HostWithInstances[],
  loading: false,
};

vi.mock('@/context/EventStreamContext', () => ({
  useEventStreamContext: () => eventStream,
}));
vi.mock('@/context/RoutingEventsContext', () => ({
  useRoutingEventsContext: () => routingEvents,
}));
vi.mock('@/hooks/useInstances', () => ({
  useInstances: () => instancesHook,
}));

const endpoint = (id: string, name = id): ApiEndpoint =>
  ({ id, path: `/v1/${id}`, name, enabled: true }) as unknown as ApiEndpoint;

function instance(id: string, alias: string, model = alias, status: Instance['status'] = 'running') {
  return {
    id,
    status,
    retry_count: 0,
    created_at: '2026-08-13T10:00:00Z',
    config: { backend_type: 'llamacpp', alias, model, host: 'h' },
  } as unknown as Instance;
}

function host(id: string, name: string, instances: Instance[]): HostWithInstances {
  return {
    id,
    name,
    url: `http://${name}:8001`,
    api_key: 'k',
    status: 'online',
    created_at: '2026-08-13T10:00:00Z',
    instances,
  } as HostWithInstances;
}

function liveRequest(overrides: Partial<RequestState> = {}): RequestState {
  return {
    request_id: 'r1',
    status: 'processing',
    model: 'chat',
    endpoint_id: 'e1',
    timestamp: '2026-08-13T12:00:00Z',
    ...overrides,
  };
}

async function renderPage() {
  const { RoutingFlow } = await import('@/components/RoutingFlow');
  return render(<RoutingFlow />);
}

const canvas = () => screen.getByTestId('react-flow');
const nodeIds = () => (canvas().getAttribute('data-nodes') ?? '').split(',').filter(Boolean);
const dimmedIds = () => (canvas().getAttribute('data-dimmed') ?? '').split(',').filter(Boolean);
const clickNode = (id: string) => fireEvent.click(screen.getByTestId(`node-${id}`));

beforeEach(() => {
  vi.restoreAllMocks();
  // The WS routing_snapshot seeds eventEndpoints on connect; the routing view
  // consumes endpoints from the snapshot, not getEndpoints().
  eventStream.endpoints = [endpoint('e1', 'prod'), endpoint('e2', 'dev')];
  eventStream.isConnected = true;
  routingEvents.requests = new Map();
  routingEvents.aggregates = null;
  routingEvents.snapshotListener = null;
  eventStream.concurrency = {};
  eventStream.getInstanceState = () => null;
  instancesHook.hosts = [
    host('h1', 'alpha', [instance('i1', 'chat', 'qwen3.6:35b'), instance('i2', 'embed', 'iris:110m')]),
    host('h2', 'beta', [instance('i3', 'chat', 'qwen3.6:35b')]),
  ];
  instancesHook.loading = false;
  spyGetRoutingState([endpoint('e1', 'prod'), endpoint('e2', 'dev')]);
});

function spyGetRoutingState(endpoints: ApiEndpoint[] | null, activeRequests: RoutingState['active_requests'] = []) {
  vi.spyOn(solarClient, 'getRoutingState').mockResolvedValue({
    schema_version: 1,
    generated_at: '2026-08-13T12:00:00Z',
    instance_states: [],
    active_requests: activeRequests,
    aggregates: { by_instance: {}, by_host: {}, by_model: {}, by_endpoint: {}, queued: 0, processing: 0, errored: 0 },
    endpoints,
  });
}

function setConnected(connected: boolean) {
  eventStream.isConnected = connected;
}

describe('RoutingFlow endpoints', () => {
  it('uses the event endpoints when the socket is connected', async () => {
    eventStream.endpoints = [endpoint('e9', 'stream')];
    await renderPage();

    await waitFor(() => expect(nodeIds()).toContain('endpoint:e9'));
    expect(solarClient.getRoutingState).not.toHaveBeenCalled();
  });

  it('polls the routing snapshot for endpoints when the socket is down', async () => {
    setConnected(false);
    vi.useFakeTimers();
    await renderPage();
    await act(async () => void vi.advanceTimersByTime(10000));
    await act(() => Promise.resolve());
    vi.useRealTimers();

    expect(solarClient.getRoutingState).toHaveBeenCalled();
    await waitFor(() => expect(nodeIds()).toContain('endpoint:e1'));
  });

  it('keeps the endpoints the client already has when the snapshot could not read the table', async () => {
    // A failed endpoint read arrives as null, not as an empty list: one bad
    // poll during an outage must not blank a column the client already holds.
    spyGetRoutingState(null);
    setConnected(false);
    vi.useFakeTimers();
    await renderPage();
    await act(async () => void vi.advanceTimersByTime(10000));
    await act(() => Promise.resolve());
    vi.useRealTimers();

    expect(solarClient.getRoutingState).toHaveBeenCalled();
    await waitFor(() => expect(nodeIds()).toEqual(expect.arrayContaining(['endpoint:e1', 'endpoint:e2'])));
  });

  it('supplies the active requests from the routed snapshot when the socket is down', async () => {
    spyGetRoutingState(
      [endpoint('e1', 'prod')],
      [
        { request_id: 'r1', model: 'chat', host_id: 'h1', instance_id: 'i1', status: 'processing' },
        { request_id: 'r2', model: 'chat', status: 'queued' },
      ],
    );
    setConnected(false);
    vi.useFakeTimers();
    await renderPage();
    await act(async () => void vi.advanceTimersByTime(10000));
    await act(() => Promise.resolve());
    vi.useRealTimers();

    expect(solarClient.getRoutingState).toHaveBeenCalled();
    await waitFor(() =>
      expect(within(screen.getByTestId('request-ticker')).getAllByText('chat').length).toBeGreaterThan(0),
    );
  });
});

describe('RoutingFlow instance-state freshness', () => {
  const bootState = (ageMs: number): RoutingState['instance_states'][number] => ({
    host_id: 'h1',
    instance_id: 'i1',
    timestamp: new Date(Date.now() - ageMs).toISOString(),
    data: { busy: true, phase: 'prefill', prefill_progress: 0.5, active_slots: 0 },
  });

  function spyRoutingStateWithStates(states: RoutingState['instance_states'], staleAfterS?: number) {
    vi.spyOn(solarClient, 'getRoutingState').mockResolvedValue({
      schema_version: 1,
      generated_at: '2026-08-13T12:00:00Z',
      ...(staleAfterS === undefined ? {} : { instance_state_stale_after_s: staleAfterS }),
      instance_states: states,
      active_requests: [],
      aggregates: { by_instance: {}, by_host: {}, by_model: {}, by_endpoint: {}, queued: 0, processing: 0, errored: 0 },
      endpoints: [endpoint('e1', 'prod')],
    } as RoutingState);
  }

  async function pollOnceWhileDown() {
    setConnected(false);
    vi.useFakeTimers();
    await renderPage();
    await act(async () => void vi.advanceTimersByTime(10000));
    await act(() => Promise.resolve());
    vi.useRealTimers();
  }

  it('ages the REST fallback states with the window the polled snapshot advertises', async () => {
    // A client that loads with the socket down never applies the WS snapshot,
    // so the window the poll advertises is the only freshness rule it can
    // honour: 15 s is inside the 60 s context default, outside a 1 s server
    // window.
    spyRoutingStateWithStates([bootState(15_000)], 1);
    await pollOnceWhileDown();

    clickNode('model:chat');

    expect(nodeIds()).toContain('host:chat:h1');
    expect(canvas().getAttribute('data-busy')).not.toContain('host:chat:h1');
  });

  it('keeps the context window when the snapshot does not advertise one', async () => {
    spyRoutingStateWithStates([bootState(15_000)]);
    await pollOnceWhileDown();

    clickNode('model:chat');

    expect(canvas().getAttribute('data-busy')).toContain('host:chat:h1');
  });

  it('retires a state that ages out on the clock while the fleet is idle', async () => {
    // No event arrives to re-render the page, so the tick is the only thing
    // that can re-evaluate isCurrentState and drop a state past the window.
    // The reported stamp is fixed: a real stream repeats the same state object
    // until the host reports again, it does not re-stamp it on every read.
    const reportedAt = new Date(Date.now() - 30_000).toISOString();
    eventStream.getInstanceState = (hostId, instanceId) =>
      hostId === 'h1' && instanceId === 'i1' ? { busy: true, active_slots: 1, reported_at: reportedAt } : null;

    vi.useFakeTimers();
    await renderPage();
    clickNode('model:chat');
    expect(canvas().getAttribute('data-busy')).toContain('host:chat:h1');

    // Reported 30 s ago against a 60 s window, so 40 s of clock moves it out.
    await act(async () => void vi.advanceTimersByTime(40_000));
    vi.useRealTimers();

    expect(canvas().getAttribute('data-busy')).not.toContain('host:chat:h1');
  });

  it('floors the aging clock so a tiny advertised window cannot rebuild in a spin', async () => {
    // The tick is a sixth of the advertised window, and that window is the
    // control plane's: a sub-second one (here 60 ms) would otherwise fire every
    // 10 ms, re-rendering the page and rebuilding the graph without pause.
    // Floored at a second, one window slice costs exactly one rebuild -- a
    // misconfigured INSTANCE_STATE_STALE_AFTER_S degrades, it does not spin.
    spyRoutingStateWithStates([], 0.06);
    setConnected(false);
    vi.useFakeTimers();
    await renderPage();
    await act(async () => void vi.advanceTimersByTime(10_000));
    await act(() => Promise.resolve());

    graphBuilds.count = 0;
    // Sliced tick by tick: one batched second would hide any interval shorter
    // than the slice, and the point is exactly how often the clock fires.
    for (let i = 0; i < 100; i += 1) {
      await act(async () => void vi.advanceTimersByTime(10));
    }
    const rebuilds = graphBuilds.count;
    vi.useRealTimers();

    expect(rebuilds).toBe(1);
  });
});

describe('RoutingFlow shape', () => {
  it('shows endpoints, the gateway and the models, and no hosts yet', async () => {
    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('endpoint:e1'));

    expect(nodeIds()).toEqual(['endpoint:e1', 'endpoint:e2', 'gateway', 'model:chat', 'model:embed']);
  });

  it('fans a model out to its hosts when it is opened, and back when closed', async () => {
    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('model:chat'));

    clickNode('model:chat');
    expect(nodeIds()).toEqual(expect.arrayContaining(['model:chat', 'host:chat:h1', 'host:chat:h2', 'model:embed']));
    // Opening one model must not drag the rest of the fleet on screen.
    expect(nodeIds()).not.toContain('host:embed:h1');

    clickNode('model:chat');
    expect(nodeIds().some((id) => id.startsWith('host:'))).toBe(false);
  });

  it('opens everything on request', async () => {
    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('model:chat'));

    fireEvent.click(screen.getByRole('button', { name: 'Expand all' }));

    expect(nodeIds()).toEqual(expect.arrayContaining(['host:chat:h1', 'host:chat:h2', 'host:embed:h1']));
  });

  it('collapses back to the models', async () => {
    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('model:chat'));
    fireEvent.click(screen.getByRole('button', { name: 'Expand all' }));

    fireEvent.click(screen.getByRole('button', { name: 'Collapse' }));

    expect(nodeIds().some((id) => id.startsWith('host:'))).toBe(false);
  });

  it('opens matching models while a search is active, since the answer is already narrow', async () => {
    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('model:chat'));

    fireEvent.change(screen.getByLabelText('Search models and hosts'), { target: { value: 'embed' } });

    expect(nodeIds()).toEqual(['endpoint:e1', 'endpoint:e2', 'gateway', 'model:embed', 'host:embed:h1']);
  });

  it('searches by host name too', async () => {
    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('model:chat'));

    fireEvent.change(screen.getByLabelText('Search models and hosts'), { target: { value: 'beta' } });

    expect(nodeIds()).toContain('host:chat:h2');
    expect(nodeIds()).not.toContain('host:chat:h1');
  });

  it('hides instances that are not running when asked', async () => {
    instancesHook.hosts = [host('h1', 'alpha', [instance('i1', 'chat'), instance('i2', 'dead', 'dead', 'stopped')])];
    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('model:dead'));

    fireEvent.click(screen.getByRole('button', { name: 'Running only' }));

    expect(nodeIds()).not.toContain('model:dead');
    expect(nodeIds()).toContain('model:chat');
  });

  it('reports how much of the fleet a filter is hiding', async () => {
    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('model:chat'));

    fireEvent.change(screen.getByLabelText('Search models and hosts'), { target: { value: 'embed' } });

    expect(screen.getByText('Shown').parentElement).toHaveTextContent('1/3');
  });

  it('adds no nodes when traffic arrives', async () => {
    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('gateway'));
    const before = nodeIds().length;
    const edges = canvas().getAttribute('data-edges');

    routingEvents.requests = new Map([
      ['r1', liveRequest({ host_id: 'h1', instance_id: 'i1' })],
      ['r2', liveRequest({ request_id: 'r2', host_id: 'h1', instance_id: 'i1' })],
    ]);
    fireEvent.click(screen.getByRole('button', { name: 'Running only' }));
    fireEvent.click(screen.getByRole('button', { name: 'Running only' }));

    expect(nodeIds()).toHaveLength(before);
    expect(canvas().getAttribute('data-edges')).toBe(edges);
  });
});

describe('RoutingFlow tracing', () => {
  it('dims everything off the path when a box is picked', async () => {
    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('model:chat'));

    clickNode('model:chat');

    expect(dimmedIds()).toEqual(['model:embed']);
  });

  it('clears the trace from the pane', async () => {
    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('model:chat'));
    clickNode('model:chat');

    fireEvent.click(screen.getByRole('button', { name: 'Collapse' }));

    expect(dimmedIds()).toEqual([]);
  });

  it('follows a live request down to the host it landed on', async () => {
    routingEvents.requests = new Map([['r1', liveRequest({ host_id: 'h1', instance_id: 'i1' })]]);
    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('model:chat'));

    fireEvent.click(within(screen.getByTestId('request-ticker')).getByText('chat'));

    // Selecting a request opens the model it is using, so the last hop exists.
    expect(nodeIds()).toContain('host:chat:h1');
    const dimmed = dimmedIds();
    expect(dimmed).not.toContain('endpoint:e1');
    expect(dimmed).not.toContain('gateway');
    expect(dimmed).not.toContain('model:chat');
    expect(dimmed).not.toContain('host:chat:h1');
    expect(dimmed).toContain('host:chat:h2');
    expect(dimmed).toContain('endpoint:e2');
  });

  it('stops at the model for a request that is still queued', async () => {
    routingEvents.requests = new Map([['r1', liveRequest({ status: 'pending' })]]);
    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('model:chat'));

    fireEvent.click(within(screen.getByTestId('request-ticker')).getByText('chat'));

    expect(nodeIds().some((id) => id.startsWith('host:'))).toBe(false);
    expect(dimmedIds()).toContain('model:embed');
  });

  it('drops the trace when the request it followed disappears', async () => {
    routingEvents.requests = new Map([['r1', liveRequest({ host_id: 'h1', instance_id: 'i1' })]]);
    const { rerender } = await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('model:chat'));
    fireEvent.click(within(screen.getByTestId('request-ticker')).getByText('chat'));
    expect(dimmedIds().length).toBeGreaterThan(0);

    routingEvents.requests = new Map();
    const { RoutingFlow } = await import('@/components/RoutingFlow');
    rerender(<RoutingFlow />);

    await waitFor(() => expect(dimmedIds()).toEqual([]));
  });
});

describe('RoutingFlow at fleet scale', () => {
  const fleet = () =>
    Array.from({ length: 50 }, (_, h) =>
      host(
        `h${h}`,
        `host${String(h).padStart(2, '0')}`,
        Array.from({ length: 4 }, (_, i) => instance(`h${h}-i${i}`, `model-${i}`)),
      ),
    );

  it('stays at one box per model until a model is opened', async () => {
    instancesHook.hosts = fleet();

    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('gateway'));

    // 2 endpoints + gateway + 4 models, out of 200 instances.
    expect(nodeIds()).toHaveLength(7);
  });

  it('caps a fan-out and rolls the rest into one box', async () => {
    instancesHook.hosts = fleet();
    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('model:model-0'));

    clickNode('model:model-0');

    // 8 hosts and a rollup, not fifty boxes.
    expect(nodeIds().filter((id) => id.startsWith('host:'))).toHaveLength(8);
    expect(nodeIds()).toContain('more:model-0');
  });

  it('shows the rest of the hosts when the rollup is picked', async () => {
    instancesHook.hosts = fleet();
    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('model:model-0'));
    clickNode('model:model-0');

    clickNode('more:model-0');

    expect(nodeIds().filter((id) => id.startsWith('host:'))).toHaveLength(50);
    expect(nodeIds()).not.toContain('more:model-0');
  });

  it('keeps a busy host out of the rollup', async () => {
    instancesHook.hosts = fleet();
    // host49 sorts last, so it is only drawn because it is under load. In the
    // snapshot architecture load is the server's call, not the client Map's.
    routingEvents.aggregates = {
      by_instance: { 'h49:h49-i0': 2 },
      by_host: { h49: 2 },
      by_model: { 'model-0': 2 },
      by_endpoint: {},
      queued: 0,
      processing: 2,
      errored: 0,
    };
    routingEvents.requests = new Map([
      ['r1', liveRequest({ model: 'model-0', host_id: 'h49', instance_id: 'h49-i0' })],
    ]);
    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('model:model-0'));

    clickNode('model:model-0');

    expect(nodeIds()).toContain('host:model-0:h49');
  });

  it('shows a loading state until the topology arrives', async () => {
    instancesHook.loading = true;
    await renderPage();

    expect(screen.getByText('Loading routing flow...')).toBeInTheDocument();
    expect(screen.queryByTestId('react-flow')).not.toBeInTheDocument();
  });
});

describe('RoutingFlow ticker', () => {
  it('never backfills terminal error history: /gateway owns that surface', async () => {
    const spy = vi.spyOn(solarClient, 'getRecentGatewayEvents');
    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('model:chat'));
    act(() => routingEvents.snapshotListener?.({}));

    expect(spy).not.toHaveBeenCalled();
  });

  it('renders no API error surface even when the aggregates carry failures', async () => {
    // /gateway owns request_error/request_reroute; this page must not grow a
    // second, contradicting error readout.
    routingEvents.aggregates = {
      by_instance: {},
      by_host: {},
      by_model: {},
      by_endpoint: {},
      queued: 0,
      processing: 2,
      errored: 7,
    };
    await renderPage();

    expect(screen.queryByText(/Failed/i)).toBeNull();
    expect(screen.queryByText(/Errors/i)).toBeNull();
    expect(screen.queryByText(/^7$/)).toBeNull();
  });

  it('lists live requests with their API key label', async () => {
    routingEvents.requests = new Map([
      ['r1', liveRequest({ model: 'chat', api_key_id: 'k1', api_key_name: 'team-alpha' })],
    ]);
    await renderPage();
    await waitFor(() => expect(nodeIds()).toContain('model:chat'));

    const ticker = screen.getByTestId('request-ticker');
    expect(within(ticker).getByText(/team-alpha/)).toBeInTheDocument();
  });
});
