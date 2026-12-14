import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import ReactFlow, {
  Background,
  BackgroundVariant,
  BaseEdge,
  Controls,
  EdgeProps,
  MiniMap,
  Node,
  ReactFlowProvider,
  getBezierPath,
  type ReactFlowState,
  useReactFlow,
  useStore,
} from 'reactflow';
import 'reactflow/dist/style.css';
import { Activity, Search, X } from 'lucide-react';
import solarClient from '@/api/client';
import { RoutingState, RoutingStateAggregates } from '@/api/types';
import { useEventStreamContext } from '@/context/EventStreamContext';
import { useRoutingEventsContext } from '@/context/RoutingEventsContext';
import { useFallbackPolling } from '@/hooks/useFallbackPolling';
import { useInstances } from '@/hooks/useInstances';
import { InstanceStateData, RequestState } from '@/hooks/eventStream/useEventStream';
import { cn } from '@/lib/utils';
import { RequestTicker } from './routing/RequestTicker';
import { SummaryBar } from './routing/SummaryBar';
import {
  BuildGraphOptions,
  FlowGraph,
  ModelNodeData,
  aliasOfRequest,
  buildFlowGraph,
  traceRequest,
  traceThrough,
} from './routing/graph';
import { Bounds, LayoutResult, atLeast, boundsOf, layoutGraph } from './routing/layout';
import { RoutingEdgeData, toFlowEdges } from './routing/flowEdges';
import { EndpointNode, GatewayNode, HostNode, ModelNode, OverflowNode } from './routing/nodes';
import {
  isCurrentState,
  snapshotInstanceStates,
  snapshotRequests,
  summarizeFlow,
  tickerRequests,
} from './routing/workload';

/**
 * Length of the straight run that ends every edge.
 *
 * Every edge into a box lands on the same centred port, so this is what makes
 * the bundle arrive as one horizontal line rather than as five curves fanning
 * into the border at their own angle.
 */
const EDGE_LANDING = 20;

/**
 * One bezier per edge, ending on a short horizontal run, with the arrowhead
 * drawn as a polygon sized by the traffic entering the target box.
 *
 * A box that several edges flow into gets its head drawn once per edge at the
 * same point: they coincide pixel-for-pixel, so it reads as a single head that
 * grows with the bundle instead of as a row of small ones.
 */
function RoutingEdge({
  id,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  style,
  label,
  data,
}: EdgeProps<RoutingEdgeData>) {
  const { headSize = 0, headColor, dimmed = false } = data ?? ({} as RoutingEdgeData);
  const span = Math.max(0, targetX - sourceX);
  // Never let the head swallow the gap it is arriving across.
  const head = headSize > 0 ? Math.min(headSize, Math.max(6, span * 0.35)) : 0;
  // Stop the stroke inside the head rather than at its tip: a stroke drawn to
  // the point shows through the antialiased edges of the triangle and makes the
  // tip look blunt.
  const stop = targetX - head * 0.55;
  const landing = Math.min(EDGE_LANDING, Math.max(0, (stop - sourceX) / 2));
  const [curve, labelX, labelY] = getBezierPath({
    sourceX,
    sourceY,
    sourcePosition,
    targetX: stop - landing,
    targetY,
    targetPosition,
  });
  const half = head * 0.55;
  return (
    <>
      <BaseEdge
        id={id}
        path={`${curve} L ${stop},${targetY}`}
        style={style}
        interactionWidth={12}
        labelX={labelX}
        labelY={labelY}
        label={label}
        labelStyle={{ fill: '#D8DEE9', fontSize: 10 }}
        labelShowBg
        labelBgStyle={{ fill: '#2E3440' }}
        labelBgPadding={[4, 2]}
        labelBgBorderRadius={3}
      />
      {head > 0 && (
        <polygon
          points={`${targetX},${targetY} ${targetX - head},${targetY - half} ${targetX - head},${targetY + half}`}
          fill={headColor}
          opacity={dimmed ? 0.1 : 1}
          className="pointer-events-none"
        />
      )}
    </>
  );
}

const EDGE_TYPES = { routing: RoutingEdge };

/** Framing a couple of boxes should not blow them up to fill the canvas. */
const MAX_ZOOM = 1;

/**
 * Fastest the instance-state clock may tick.
 *
 * The tick length is a fraction of the server-owned freshness window, so a
 * misconfigured control plane (`INSTANCE_STATE_STALE_AFTER_S=0`, or a value
 * under a second) would otherwise schedule a near-zero interval: the page
 * would re-render and the graph rebuild in a continuous loop. One tick per
 * second is the most an absurd window is allowed to cost.
 */
const INSTANCE_STATE_TICK_FLOOR_MS = 1_000;

// Must be stable: React Flow remounts every node when this object changes.
const nodeTypes = {
  endpoint: EndpointNode,
  gateway: GatewayNode,
  model: ModelNode,
  host: HostNode,
  overflow: OverflowNode,
};

const canvasWidth = (state: ReactFlowState) => state.width;
const canvasHeight = (state: ReactFlowState) => state.height;

function createEmptyAggregates(): RoutingStateAggregates {
  return {
    by_instance: {},
    by_host: {},
    by_model: {},
    by_endpoint: {},
    queued: 0,
    processing: 0,
    errored: 0,
  };
}

interface Trace {
  nodes: Set<string>;
  edges: Set<string>;
  /** Node id when a box was clicked, request id when a ticker row was. */
  origin: string;
  from: 'node' | 'request';
}

/**
 * The routing flowchart: endpoint -> gateway -> model -> host.
 *
 * Only the models are drawn by default. Fifty hosts across a handful of models
 * is several hundred edges, which no layout makes readable, so a model's hosts
 * appear when it is opened -- and any request can be clicked to trace the exact
 * path it took.
 */
export function RoutingFlow() {
  return (
    <ReactFlowProvider>
      <RoutingFlowCanvas />
    </ReactFlowProvider>
  );
}

function RoutingFlowCanvas() {
  const { requests: wsRequests, aggregates: wsAggregates } = useRoutingEventsContext();
  const {
    getInstanceState,
    endpoints: eventEndpoints,
    isConnected,
    concurrency: wsConcurrency,
    instanceStateStaleMs,
  } = useEventStreamContext();
  const { hosts, loading } = useInstances();
  const { fitBounds } = useReactFlow();
  const canvas = { width: useStore(canvasWidth), height: useStore(canvasHeight) };

  const [search, setSearch] = useState('');
  const [runningOnly, setRunningOnly] = useState(false);
  const [expanded, setExpanded] = useState<ReadonlySet<string>>(new Set());
  const [showAllHosts, setShowAllHosts] = useState<ReadonlySet<string>>(new Set());
  const [trace, setTrace] = useState<Trace | null>(null);

  // While the socket is down the routing view falls back to the authoritative
  // snapshot, which supplies both the endpoints and the active requests in a
  // single payload. The WS `routing_snapshot` already seeds eventEndpoints on
  // connect, so a healthy socket never needs the REST side.
  const [fallback, setFallback] = useState<RoutingState | null>(null);
  useFallbackPolling(
    () => {
      solarClient
        .getRoutingState()
        .then(setFallback)
        .catch((err) => console.error('Failed to fetch routing state:', err));
    },
    { enabled: !isConnected, intervalMs: 10000 },
  );

  // The authoritative snapshot only carries in-flight requests, so the ticker
  // is fed straight from the request Map: a finished request leaves as soon as
  // its terminal event lands, and a missed one is dropped by the next
  // reconciliation snapshot. No client-side error history lives here — that
  // surface is /gateway's Errors & Reroutes panel.

  const requests = useMemo(
    () => (isConnected ? wsRequests : snapshotRequests(fallback)),
    [isConnected, wsRequests, fallback],
  );
  const requestList = useMemo(() => Array.from(requests.values()), [requests]);

  // A snapshot built while the endpoint table was unreadable carries null, not
  // an empty list, so one failed read during an outage keeps the endpoints the
  // client already holds instead of blanking the column (the same rule
  // applyRoutingSnapshot applies to the WS snapshot).
  const endpoints = useMemo(
    () => (isConnected ? eventEndpoints : (fallback?.endpoints ?? eventEndpoints)),
    [isConnected, eventEndpoints, fallback],
  );

  // Server-computed aggregates are authoritative for the routing view's load
  // bars and totals: connected mode uses the ones the WS snapshot carried,
  // disconnected mode the REST mirror's. Before the first snapshot lands there
  // are none yet, so the view renders at zero load rather than guessing.
  const aggregates = useMemo(
    () => (isConnected ? wsAggregates : (fallback?.aggregates ?? null)),
    [isConnected, wsAggregates, fallback],
  );
  const graphAggregates = useMemo(() => aggregates ?? createEmptyAggregates(), [aggregates]);
  // Connected mode reads the live per-user counts off the socket; the REST
  // fallback carries the same numbers inside its snapshot aggregates.
  const concurrency = useMemo(
    () => (isConnected ? wsConcurrency : (fallback?.aggregates?.by_model_user ?? {})),
    [isConnected, wsConcurrency, fallback],
  );

  const fallbackStates = useMemo(() => snapshotInstanceStates(fallback), [fallback]);

  // The REST mirror advertises the same `instance_state_stale_after_s` the WS
  // snapshot does, but a client that loads with the socket down never applies
  // that snapshot -- so the polled states age with the window the poll carries,
  // falling back to the context value only when it carries none. One freshness
  // rule, whichever transport delivered the state.
  const fallbackStateStaleMs =
    typeof fallback?.instance_state_stale_after_s === 'number'
      ? fallback.instance_state_stale_after_s * 1000
      : instanceStateStaleMs;

  // Instance states age out client-side (isCurrentState), and when the fleet
  // is idle no event would otherwise trigger the re-render that drops them --
  // so re-evaluate on a slow clock instead of waiting for traffic. The tick
  // stores the wall-clock read and `getState` ages against it, which makes the
  // reading a real input of the graph memo: a tick that merely re-rendered the
  // page left the memo holding states it had already judged current, so a
  // silent instance kept showing its last state until the next event. The
  // window is the server's, so the interval is floored: a control plane that
  // advertises a sub-second window must not turn this clock into a loop.
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const staleWindow = Math.min(instanceStateStaleMs, fallbackStateStaleMs);
    const tickMs = Math.max(INSTANCE_STATE_TICK_FLOOR_MS, Math.min(staleWindow / 6, 15_000));
    const id = setInterval(() => setNow(Date.now()), tickMs);
    return () => clearInterval(id);
  }, [instanceStateStaleMs, fallbackStateStaleMs]);

  const getState = useCallback(
    (hostId: string, instanceId: string): InstanceStateData | null | undefined => {
      if (isConnected) {
        const state = getInstanceState(hostId, instanceId);
        return isCurrentState(state, now, instanceStateStaleMs) ? state : null;
      }
      const state = fallbackStates.get(`${hostId}:${instanceId}`) ?? null;
      return isCurrentState(state, now, fallbackStateStaleMs) ? state : null;
    },
    [isConnected, getInstanceState, fallbackStates, instanceStateStaleMs, fallbackStateStaleMs, now],
  );

  // A search is already a narrow answer, so showing its hosts costs nothing
  // and saves opening each match by hand.
  const searching = search.trim().length > 0;

  // Hosts drawn per model on the previous build. The fan-out cap prefers what
  // is already on screen, so a host that picks up traffic does not displace one
  // mid-stream and force a relayout; it waits for a free slot.
  const shownHostsRef = useRef<Map<string, string[]>>(new Map());

  // The traced request's id, when the trace came from the ticker. The graph
  // needs it to draw that request's host even if the cap hid it; keying the
  // memo on the id (not on the trace object) keeps the rebuild finite.
  const tracedRequestId = trace?.from === 'request' ? trace.origin : null;

  const graph = useMemo(() => {
    const options: BuildGraphOptions = {
      hosts,
      endpoints,
      getInstanceState: getState,
      aggregates: graphAggregates,
      concurrency,
      search,
      runningOnly,
      expanded,
      expandAll: searching,
      showAllHosts,
      previousHosts: shownHostsRef.current,
    };
    const built = buildFlowGraph(options);
    // The fan-out cap may have rolled the traced request's host into the
    // overflow node, which would silently cut the trace at the model. Its alias
    // is resolved exactly as the trace resolves it, and the host is forced into
    // the graph so the last hop exists. Keyed on the request id, not on the
    // `trace` object: the trace effect below rebuilds that object every time
    // the graph moves, and a dependency on it would rebuild forever.
    const traced = tracedRequestId ? requests.get(tracedRequestId) : undefined;
    const tracedAlias = traced ? aliasOfRequest(built, traced) : null;
    if (!traced?.host_id || !tracedAlias) return built;
    return buildFlowGraph({
      ...options,
      forceHosts: new Map([[tracedAlias, [traced.host_id]]]),
    });
  }, [
    hosts,
    endpoints,
    getState,
    graphAggregates,
    concurrency,
    search,
    runningOnly,
    expanded,
    searching,
    showAllHosts,
    tracedRequestId,
    requests,
  ]);

  // Recorded after commit, never during render: a render React throws away must
  // not leave the sticky host set from a graph nobody saw, or the next
  // committed graph would keep hosts that were never on screen.
  useEffect(() => {
    shownHostsRef.current = graph.shownHosts;
  }, [graph]);

  const layout = useStableLayout(graph);
  const nodes = useMemo(() => toFlowNodes(graph, layout, trace), [graph, layout, trace]);
  const edges = useMemo(() => toFlowEdges(graph, trace), [graph, trace]);

  const ticker = useMemo(() => tickerRequests(requestList), [requestList]);
  const totals = useMemo(
    () => summarizeFlow(hosts, endpoints.length, graphAggregates),
    [hosts, endpoints.length, graphAggregates],
  );

  // A trace frames its own path: fitting the whole fleet around it would zoom
  // out past being able to read a box. The frame comes from the layout rather
  // than from React Flow, which cannot measure a node until it has painted.
  const shape = graph.nodes.length;
  const frame = useRef<Bounds>({ x: 0, y: 0, width: 0, height: 0 });
  frame.current = atLeast(boundsOf(graph, layout, trace?.nodes), canvas, MAX_ZOOM);
  // Reframe when the graph changes shape or the traced path does -- but not as
  // traffic moves, which would yank the viewport several times a second. Keying
  // on the path rather than on the node it started from matters because opening
  // a model extends its own trace, and the new hosts belong in view.
  const framed = trace ? [...trace.nodes].sort().join() : String(shape);
  useEffect(() => {
    fitBounds(frame.current, { padding: 0.15, duration: 300 });
  }, [framed, fitBounds]);

  const toggleModel = useCallback((alias: string) => {
    setExpanded((current) => {
      const next = new Set(current);
      if (!next.delete(alias)) next.add(alias);
      return next;
    });
  }, []);

  const onNodeClick = useCallback(
    (_: unknown, node: Node) => {
      const data = node.data as { kind?: string; alias?: string };
      if (data.kind === 'overflow' && data.alias) {
        setShowAllHosts((current) => new Set([...current, data.alias!]));
        return;
      }
      if (data.kind === 'model' && data.alias) toggleModel(data.alias);
      setTrace((current) =>
        current?.origin === node.id ? null : { ...traceThrough(graph, node.id), origin: node.id, from: 'node' },
      );
    },
    [graph, toggleModel],
  );

  const onRequestClick = useCallback(
    (request: RequestState) => {
      if (trace?.origin === request.request_id) {
        setTrace(null);
        return;
      }
      // Open the model the request is using, so its host is on screen to trace.
      const alias = aliasOfRequest(graph, request);
      if (alias && request.host_id && !expanded.has(alias)) {
        setExpanded(new Set([...expanded, alias]));
      }
      setTrace({ ...traceRequest(graph, request, alias), origin: request.request_id, from: 'request' });
    },
    [graph, trace, expanded],
  );

  // A trace is computed against the graph that existed when it was made, and
  // that graph then changes underneath it: opening a model adds the hosts the
  // trace should cover, and a request gains a host once it is routed. Redo it
  // whenever the graph moves, and drop it when its subject is gone.
  const origin = trace?.origin ?? null;
  const from = trace?.from ?? null;
  useEffect(() => {
    if (!origin) return;

    if (from === 'node') {
      if (!graph.nodes.some((node) => node.id === origin)) {
        setTrace(null);
        return;
      }
      setTrace({ ...traceThrough(graph, origin), origin, from });
      return;
    }

    const request = requests.get(origin);
    if (!request || request.removing) {
      setTrace(null);
      return;
    }
    setTrace({ ...traceRequest(graph, request, aliasOfRequest(graph, request)), origin, from: 'request' });
  }, [graph, requests, origin, from]);

  const clear = () => {
    setTrace(null);
    setExpanded(new Set());
    setShowAllHosts(new Set());
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center" style={{ height: 'calc(100vh - 60px)' }}>
        <div className="text-xl text-nord-4">Loading routing flow...</div>
      </div>
    );
  }

  return (
    <div className="p-4 flex flex-col gap-3" style={{ height: 'calc(100vh - 60px)' }}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <Activity className="text-nord-8" />
          <h1 className="text-2xl font-semibold text-nord-6">Routing</h1>
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          <div className="relative">
            <Search size={14} className="absolute left-2 top-1/2 -translate-y-1/2 text-nord-4" />
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search models and hosts"
              aria-label="Search models and hosts"
              className="bg-nord-2 text-nord-6 border border-nord-3 rounded pl-7 pr-7 py-1 w-60 placeholder:text-nord-4"
            />
            {search && (
              <button
                onClick={() => setSearch('')}
                aria-label="Clear search"
                className="absolute right-1.5 top-1/2 -translate-y-1/2 text-nord-4 hover:text-nord-6"
              >
                <X size={14} />
              </button>
            )}
          </div>

          <button
            onClick={() => setRunningOnly((v) => !v)}
            aria-pressed={runningOnly}
            className={cn(
              'px-2 py-1 rounded border text-xs',
              runningOnly
                ? 'bg-nord-10 text-nord-6 border-nord-10'
                : 'bg-nord-2 text-nord-4 border-nord-3 hover:bg-nord-3',
            )}
            title="Hide instances that are not running"
          >
            Running only
          </button>

          <button
            onClick={() => {
              setExpanded(new Set(graph.aliases));
              setTrace(null);
            }}
            className="px-2 py-1 rounded border border-nord-3 bg-nord-2 text-nord-4 text-xs hover:bg-nord-3"
            title="Show the hosts behind every model"
          >
            Expand all
          </button>

          {(expanded.size > 0 || trace) && (
            <button
              onClick={clear}
              className="px-2 py-1 rounded border border-nord-3 bg-nord-2 text-nord-4 text-xs hover:bg-nord-3"
            >
              Collapse
            </button>
          )}
        </div>
      </div>

      <div className="flex items-center justify-between gap-3">
        <SummaryBar totals={totals} shown={graph.instanceCount} total={totals.instancesTotal} />
        <span className="text-xs text-nord-4 shrink-0">
          {expanded.size > 0 ? 'Click a model to close it' : 'Click a model to see its hosts'}
        </span>
      </div>

      <div className="flex-1 min-h-0 grid grid-cols-1 xl:grid-cols-[1fr_18rem] gap-3">
        <div className="bg-nord-1 border border-nord-3 rounded overflow-hidden relative">
          <ReactFlow
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            edgeTypes={EDGE_TYPES}
            onNodeClick={onNodeClick}
            onPaneClick={() => setTrace(null)}
            nodesDraggable={false}
            nodesConnectable={false}
            elementsSelectable={false}
            proOptions={{ hideAttribution: true }}
            minZoom={0.1}
            maxZoom={1.5}
            fitView
            fitViewOptions={{ padding: 0.15, maxZoom: 1 }}
          >
            <Background variant={BackgroundVariant.Dots} gap={20} size={1} color="#3B4252" />
            <Controls showInteractive={false} />
            {/* Only worth the corner it covers once the graph outgrows the screen. */}
            {shape > 24 && (
              <MiniMap
                pannable
                zoomable
                nodeColor={miniMapColor}
                nodeStrokeWidth={0}
                maskColor="rgba(46, 52, 64, 0.6)"
                style={{
                  backgroundColor: 'rgba(59, 66, 82, 0.85)',
                  border: '1px solid #4C566A',
                  width: 160,
                  height: 108,
                }}
              />
            )}
          </ReactFlow>
        </div>

        <RequestTicker requests={ticker} onSelect={onRequestClick} selectedId={trace?.origin} />
      </div>
    </div>
  );
}

/**
 * dagre only needs to run when the graph's shape changes. Traffic updates
 * arrive several times a second and must not move any box.
 */
function useStableLayout(graph: FlowGraph): LayoutResult {
  const cache = useRef<{ signature: string; result: LayoutResult } | null>(null);
  const signature = graph.nodes.map((node) => `${node.id}:${node.width}x${node.height}`).join('|');
  if (!cache.current || cache.current.signature !== signature) {
    cache.current = { signature, result: layoutGraph(graph) };
  }
  return cache.current.result;
}

function toFlowNodes(graph: FlowGraph, layout: LayoutResult, trace: Trace | null): Node[] {
  return graph.nodes.map((node) => ({
    id: node.id,
    type: node.kind,
    position: layout.positions.get(node.id) ?? { x: 0, y: 0 },
    // Size lives on the node component. Passing it here too marks the nodes as
    // measured: without it, React Flow sets `visibility: hidden` on every node
    // until its ResizeObserver re-measures, and this array is rebuilt on every
    // graph change, so a lost re-measure cycle blanks the whole canvas. The
    // sizes are exactly what NodeBox renders, so the wrapper box React Flow
    // draws behind each node aligns pixel-for-pixel.
    width: node.width,
    height: node.height,
    data: { ...node.data, dimmed: trace ? !trace.nodes.has(node.id) : false, selected: trace?.origin === node.id },
  }));
}

function miniMapColor(node: Node): string {
  const data = node.data as (ModelNodeData | { kind?: string; color?: string; status?: string }) & {
    kind?: string;
  };
  if (data.kind === 'endpoint') return (data as { color?: string }).color ?? '#5E81AC';
  if (data.kind === 'gateway') return '#5E81AC';
  if (data.kind === 'model') return (data as ModelNodeData).inFlight > 0 ? '#88C0D0' : '#4C566A';
  const status = (data as { status?: string }).status;
  if (status === 'failed') return '#BF616A';
  return status === 'running' ? '#A3BE8C' : '#434C5E';
}
