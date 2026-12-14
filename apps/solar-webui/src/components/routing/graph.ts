/**
 * Builds the routing flowchart: endpoint -> gateway -> model -> host.
 *
 * Two things keep it readable at fleet scale. Traffic is aggregated onto edge
 * weights, so load never adds nodes; and the host column is drawn per expanded
 * model, so the picture never contains every model-to-host pair at once --
 * fifty hosts times a handful of models is a hairball no layout can fix.
 *
 * Nodes also carry their own size, because the previous graph derived
 * positions from constants that nothing enforced on the rendered node, and
 * boxes collided as soon as one grew a line of text.
 */

import { HostStatus, HostWithInstances, InstanceStatus, ModelUserCount, RoutingStateAggregates } from '@/api/types';
import { InstanceStateData, RequestState } from '@/hooks/eventStream/useEventStream';
import { seriesColor } from '@/components/charts/chartTheme';
import { InstanceCell, apiKeyLabel, buildCells, collator, modelUsers } from './workload';

export const GATEWAY_NODE_ID = 'gateway';

/** Rendered size per node kind. The node components read the same numbers. */
export const NODE_SIZE = {
  endpoint: { width: 168, height: 48 },
  gateway: { width: 196, height: 96 },
  // Taller than the other boxes: the model node carries the live per-user
  // concurrency line (name ×N) as well as its running/host tallies.
  model: { width: 216, height: 92 },
  host: { width: 216, height: 76 },
  overflow: { width: 216, height: 56 },
} as const;

/**
 * Hosts drawn individually before the rest roll up into one box. A model on
 * thirty hosts is not thirty things you want to read; it is a handful that are
 * busy or broken, and a count.
 */
export const MAX_HOSTS_PER_MODEL = 8;

export type FlowNodeKind = keyof typeof NODE_SIZE;

export interface ModelUserLabel {
  /** The key's id; null for the management-traffic bucket. Stable list key. */
  api_key_id: string | null;
  label: string;
  count: number;
}

export interface EndpointNodeData {
  kind: 'endpoint';
  label: string;
  color: string;
  inFlight: number;
}

export interface GatewayNodeData {
  kind: 'gateway';
  queued: number;
  processing: number;
  hostsOnline: number;
  hostsTotal: number;
}

export interface ModelNodeData {
  kind: 'model';
  alias: string;
  /** Underlying model id, when it says something the alias does not. */
  model: string | null;
  category: string;
  hosts: number;
  instances: number;
  running: number;
  inFlight: number;
  /** Cluster-wide per-API-key counts, biggest first (server-computed). */
  users: ModelUserLabel[];
  expanded: boolean;
}

export interface HostNodeData {
  kind: 'host';
  hostName: string;
  hostStatus: HostStatus;
  alias: string;
  /** Worst status among this host's instances of the model. */
  status: InstanceStatus;
  instances: number;
  running: number;
  inFlight: number;
  state: InstanceStateData | null;
}

export interface OverflowNodeData {
  kind: 'overflow';
  alias: string;
  hosts: number;
  running: number;
  instances: number;
  inFlight: number;
}

export type FlowNodeData = EndpointNodeData | GatewayNodeData | ModelNodeData | HostNodeData | OverflowNodeData;

export interface FlowGraphNode {
  id: string;
  kind: FlowNodeKind;
  width: number;
  height: number;
  data: FlowNodeData;
}

export type EdgeTone = 'idle' | 'ready' | 'active';

export interface FlowGraphEdge {
  id: string;
  source: string;
  target: string;
  /** Unfinished requests currently on this hop. */
  inFlight: number;
  tone: EdgeTone;
  /** Endpoint colour, so a request keeps its identity along the path. */
  color?: string;
  /** Instances behind a model-to-host hop, when a host runs more than one. */
  multiplicity?: number;
}

export interface FlowGraph {
  nodes: FlowGraphNode[];
  edges: FlowGraphEdge[];
  /** Models present after filtering, in render order. */
  aliases: string[];
  instanceCount: number;
  /** `hostId:instanceId` to alias, so a routed request can find its model. */
  aliasByInstance: Map<string, string>;
  /**
   * Host ids drawn per expanded alias. Feed this back as `previousHosts` on the
   * next build so the visible host set stays put while traffic moves.
   */
  shownHosts: Map<string, string[]>;
}

export interface BuildGraphOptions {
  hosts: HostWithInstances[];
  endpoints: { id: string; name: string }[];
  getInstanceState: (hostId: string, instanceId: string) => InstanceStateData | null | undefined;
  /** Server-computed in-flight/totals, authoritative for the hop loads and the
   * gateway tallies. */
  aggregates: RoutingStateAggregates;
  /** Cluster-wide per-model/per-user counts, rendered on the model nodes. */
  concurrency?: Record<string, ModelUserCount[]>;
  search?: string;
  runningOnly?: boolean;
  /** Aliases whose host column is drawn. */
  expanded?: ReadonlySet<string>;
  /** Draw every model's hosts, whatever `expanded` says. */
  expandAll?: boolean;
  /** Aliases drawn host by host, past the usual cap. */
  showAllHosts?: ReadonlySet<string>;
  /**
   * Host ids drawn for each alias on the previous build (the `shownHosts` of
   * the previous graph). The cap keeps the drawn hosts sticky: a host that
   * starts taking traffic is only given a box when a slot is free.
   */
  previousHosts?: ReadonlyMap<string, readonly string[]>;
  /**
   * Host ids that must be drawn for an alias whatever the cap says, keyed like
   * `previousHosts` (the host a traced request is on). A trace is only useful
   * if its last hop exists, so these never roll into the overflow node.
   */
  forceHosts?: ReadonlyMap<string, readonly string[]>;
}

export function endpointNodeId(endpointId: string): string {
  return `endpoint:${endpointId}`;
}

export function modelNodeId(alias: string): string {
  return `model:${alias}`;
}

export function hostNodeId(alias: string, hostId: string): string {
  return `host:${alias}:${hostId}`;
}

export function overflowNodeId(alias: string): string {
  return `more:${alias}`;
}

function toneOf(inFlight: number, running: number): EdgeTone {
  if (inFlight > 0) return 'active';
  return running > 0 ? 'ready' : 'idle';
}

/** Aggregate of one alias on one host, which is what a model-to-host hop means. */
interface HostBinding {
  hostId: string;
  hostName: string;
  hostStatus: HostStatus;
  cells: InstanceCell[];
}

export function buildFlowGraph({
  hosts,
  endpoints,
  getInstanceState,
  aggregates,
  concurrency = {},
  search = '',
  runningOnly = false,
  expanded,
  expandAll = false,
  showAllHosts,
  previousHosts,
  forceHosts,
}: BuildGraphOptions): FlowGraph {
  const cells = buildCells({ hosts, getInstanceState, aggregates, search, runningOnly });
  const models = groupByAlias(cells);
  const aliasOfCell = new Map(cells.map((cell) => [cell.key, cell.alias]));
  const traffic = tallyTraffic(aggregates, aliasOfCell);

  const nodes: FlowGraphNode[] = [];
  const edges: FlowGraphEdge[] = [];
  const shownHosts = new Map<string, string[]>();

  endpoints.forEach((endpoint, index) => {
    const inFlight = traffic.byEndpoint.get(endpoint.id) ?? 0;
    const color = seriesColor(index);
    nodes.push({
      id: endpointNodeId(endpoint.id),
      kind: 'endpoint',
      ...NODE_SIZE.endpoint,
      data: { kind: 'endpoint', label: endpoint.name, color, inFlight },
    });
    edges.push({
      id: `${endpointNodeId(endpoint.id)}->${GATEWAY_NODE_ID}`,
      source: endpointNodeId(endpoint.id),
      target: GATEWAY_NODE_ID,
      inFlight,
      tone: toneOf(inFlight, 1),
      color,
    });
  });

  nodes.push({
    id: GATEWAY_NODE_ID,
    kind: 'gateway',
    ...NODE_SIZE.gateway,
    data: {
      kind: 'gateway',
      queued: traffic.queued,
      processing: traffic.processing,
      hostsOnline: hosts.filter((host) => host.status === 'online').length,
      hostsTotal: hosts.length,
    },
  });

  const aliases = [...models.keys()].sort(collator.compare);

  for (const alias of aliases) {
    const bindings = models.get(alias)!;
    const modelCells = [...bindings.values()].flatMap((binding) => binding.cells);
    const inFlight = traffic.byModel.get(alias) ?? 0;
    const users = modelUsers(concurrency, alias).map((user) => ({
      api_key_id: user.api_key_id,
      label: apiKeyLabel(user.api_key_id, user.api_key_name),
      count: user.count,
    }));
    const isExpanded = expandAll || (expanded?.has(alias) ?? false);
    const running = modelCells.filter((cell) => cell.status === 'running').length;
    const underlying = modelCells.find((cell) => cell.model && cell.model !== alias)?.model ?? null;

    nodes.push({
      id: modelNodeId(alias),
      kind: 'model',
      ...NODE_SIZE.model,
      data: {
        kind: 'model',
        alias,
        model: underlying,
        category: modelCells[0]?.category ?? 'generation',
        hosts: bindings.size,
        instances: modelCells.length,
        running,
        inFlight,
        users,
        expanded: isExpanded,
      },
    });

    edges.push({
      id: `${GATEWAY_NODE_ID}->${modelNodeId(alias)}`,
      source: GATEWAY_NODE_ID,
      target: modelNodeId(alias),
      inFlight,
      tone: toneOf(inFlight, running),
    });

    if (!isExpanded) continue;

    const all = [...bindings.values()];
    // Sticky on purpose: the cap keeps the hosts already on screen, so traffic
    // moving between hosts never changes the node-id list (which would make
    // useStableLayout relay out the whole block mid-stream). Only non-traffic
    // facts (a failure, a traced request) may take a slot from that set.
    const shown = showAllHosts?.has(alias)
      ? all
      : pickInteresting(all, previousHosts?.get(alias), forceHosts?.get(alias));
    shownHosts.set(
      alias,
      shown.map((binding) => binding.hostId),
    );
    const hidden = all.filter((binding) => !shown.includes(binding));

    for (const binding of [...shown].sort((a, b) => collator.compare(a.hostName, b.hostName))) {
      const bindingInFlight = traffic.byBinding.get(bindingKey(alias, binding.hostId)) ?? 0;
      const bindingRunning = binding.cells.filter((cell) => cell.status === 'running').length;

      nodes.push({
        id: hostNodeId(alias, binding.hostId),
        kind: 'host',
        ...NODE_SIZE.host,
        data: {
          kind: 'host',
          hostName: binding.hostName,
          hostStatus: binding.hostStatus,
          alias,
          status: worstStatus(binding.cells),
          instances: binding.cells.length,
          running: bindingRunning,
          inFlight: binding.cells.reduce((sum, cell) => sum + cell.inFlight, 0),
          state: busiestState(binding.cells),
        },
      });

      edges.push({
        id: `${modelNodeId(alias)}->${hostNodeId(alias, binding.hostId)}`,
        source: modelNodeId(alias),
        target: hostNodeId(alias, binding.hostId),
        inFlight: bindingInFlight,
        tone: toneOf(bindingInFlight, bindingRunning),
        multiplicity: binding.cells.length,
      });
    }

    if (hidden.length === 0) continue;

    const hiddenCells = hidden.flatMap((binding) => binding.cells);
    const hiddenInFlight = hidden.reduce(
      (acc, binding) => acc + (traffic.byBinding.get(bindingKey(alias, binding.hostId)) ?? 0),
      0,
    );

    nodes.push({
      id: overflowNodeId(alias),
      kind: 'overflow',
      ...NODE_SIZE.overflow,
      data: {
        kind: 'overflow',
        alias,
        hosts: hidden.length,
        instances: hiddenCells.length,
        running: hiddenCells.filter((cell) => cell.status === 'running').length,
        inFlight: hiddenInFlight,
      },
    });

    edges.push({
      id: `${modelNodeId(alias)}->${overflowNodeId(alias)}`,
      source: modelNodeId(alias),
      target: overflowNodeId(alias),
      inFlight: hiddenInFlight,
      tone: toneOf(hiddenInFlight, 0),
      multiplicity: hidden.length,
    });
  }

  return { nodes, edges, aliases, instanceCount: cells.length, aliasByInstance: aliasOfCell, shownHosts };
}

function bindingKey(alias: string, hostId: string): string {
  return `${alias}|${hostId}`;
}

/**
 * The hosts worth a box of their own.
 *
 * Three rules, in order, and the order is the policy:
 *
 * 1. `force` wins. A traced request's host is the last hop of a path the user
 *    asked to see; rolling it into the overflow node would silently truncate
 *    the trace.
 * 2. `previous` is sticky. Load is part of the ranking, so re-picking from
 *    scratch swapped a host in and out as requests arrived and left, which
 *    changed the node ids and made `useStableLayout` run dagre mid-traffic.
 *    Kept hosts win over traffic: a host that starts taking load only gets a
 *    box when a slot is free.
 * 3. A `failed` host claims a slot anyway. A failure is a fact about the fleet,
 *    not about load, so it cannot wait for traffic to leave another host. When
 *    the column is full it displaces the lowest-priority kept host that is
 *    doing nothing: no traffic in flight, no busy GPU, not already failing.
 *    Among those it prefers one with nothing running at all -- the box that
 *    says the least. A host carrying traffic is never displaced: load is what
 *    the sticky set exists to keep still.
 *
 * Whatever is left fills any free slots by the ranking below (load, then
 * failures, then busy, then running, then idle), then by name. Whatever does
 * not make the cut is still counted, just rolled into one node -- twenty idle
 * hosts say the same thing twenty times.
 */
function pickInteresting(
  bindings: HostBinding[],
  previous: readonly string[] = [],
  force: readonly string[] = [],
): HostBinding[] {
  if (bindings.length <= MAX_HOSTS_PER_MODEL) return bindings;

  const byHostId = new Map(bindings.map((binding) => [binding.hostId, binding]));
  const picked: HostBinding[] = [];
  const forced = new Set(force);

  const take = (hostId: string): void => {
    const binding = byHostId.get(hostId);
    if (!binding) return;
    byHostId.delete(hostId);
    picked.push(binding);
  };

  // 1. Forced hosts are drawn unconditionally; the cap only bounds the
  //    discretionary picks (in practice this is one traced request's host).
  for (const hostId of force) take(hostId);

  // 2. The previous column stays put.
  for (const hostId of previous) {
    if (picked.length >= MAX_HOSTS_PER_MODEL) break;
    take(hostId);
  }

  const score = (binding: HostBinding) => {
    if (binding.cells.some((cell) => cell.inFlight > 0)) return 1;
    if (binding.cells.some((cell) => cell.status === 'failed')) return 2;
    if (binding.cells.some((cell) => cell.state?.busy)) return 3;
    if (binding.cells.some((cell) => cell.status === 'running')) return 4;
    return 5;
  };

  // 3. A failing host the cap hid displaces a kept host that is doing nothing:
  //    no traffic in flight, no busy GPU, not itself failing. Traffic protects
  //    a host from displacement, so a failure -- not load -- is the only thing
  //    that can shrink the sticky set.
  const hiddenFailed = [...byHostId.values()]
    .filter((binding) => binding.cells.some((cell) => cell.status === 'failed'))
    .sort((a, b) => collator.compare(a.hostName, b.hostName));
  for (const binding of hiddenFailed) {
    if (picked.length < MAX_HOSTS_PER_MODEL) {
      take(binding.hostId);
      continue;
    }
    const victims = picked
      .filter(
        (candidate) =>
          !forced.has(candidate.hostId) &&
          !candidate.cells.some((cell) => cell.inFlight > 0 || cell.state?.busy || cell.status === 'failed'),
      )
      .sort((a, b) => score(b) - score(a) || collator.compare(b.hostName, a.hostName));
    const victim = victims[0];
    if (!victim) break; // every drawn host is working; the failure waits its turn
    picked.splice(picked.indexOf(victim), 1);
    take(binding.hostId);
  }

  const free = MAX_HOSTS_PER_MODEL - picked.length;
  if (free <= 0) return picked;

  const ranked = [...byHostId.values()]
    .sort((a, b) => score(a) - score(b) || collator.compare(a.hostName, b.hostName))
    .slice(0, free);

  return [...picked, ...ranked];
}

function groupByAlias(cells: InstanceCell[]): Map<string, Map<string, HostBinding>> {
  const models = new Map<string, Map<string, HostBinding>>();
  for (const cell of cells) {
    let bindings = models.get(cell.alias);
    if (!bindings) {
      bindings = new Map();
      models.set(cell.alias, bindings);
    }
    let binding = bindings.get(cell.hostId);
    if (!binding) {
      binding = { hostId: cell.hostId, hostName: cell.hostName, hostStatus: cell.hostStatus, cells: [] };
      bindings.set(cell.hostId, binding);
    }
    binding.cells.push(cell);
  }
  return models;
}

/** Failures first: a host with one broken instance is worth looking at. */
function worstStatus(cells: InstanceCell[]): InstanceStatus {
  if (cells.some((cell) => cell.status === 'failed')) return 'failed';
  if (cells.some((cell) => cell.status === 'running')) return 'running';
  return cells[0]?.status ?? 'stopped';
}

function busiestState(cells: InstanceCell[]): InstanceStateData | null {
  const withState = cells.filter((cell) => cell.state);
  if (withState.length === 0) return null;
  return (withState.find((cell) => cell.state?.busy) ?? withState[0]).state;
}

interface Traffic {
  byEndpoint: Map<string, number>;
  byModel: Map<string, number>;
  byBinding: Map<string, number>;
  queued: number;
  processing: number;
}

/**
 * Rolls the server snapshot's counts onto the hops they describe.
 *
 * Every load number on the page is server-computed: the browser owns none of it,
 * because its request Map is only the slice this tab has seen. Model->host
 * bindings are derived from the per-instance counts so an opened model's cells
 * stay in step without a second source of truth.
 */
function tallyTraffic(aggregates: RoutingStateAggregates, aliasOfCell: Map<string, string>): Traffic {
  const byEndpoint = new Map<string, number>(Object.entries(aggregates.by_endpoint ?? {}));
  const byModel = new Map<string, number>(Object.entries(aggregates.by_model ?? {}));
  const byBinding = new Map<string, number>();

  for (const [cellKeyValue, inFlight] of Object.entries(aggregates.by_instance ?? {})) {
    const alias = aliasOfCell.get(cellKeyValue);
    const sep = cellKeyValue.indexOf(':');
    if (!alias || sep === -1) continue;
    const key = bindingKey(alias, cellKeyValue.slice(0, sep));
    byBinding.set(key, (byBinding.get(key) ?? 0) + inFlight);
  }

  return {
    byEndpoint,
    byModel,
    byBinding,
    queued: aggregates.queued,
    processing: aggregates.processing,
  };
}

function aliasFor(
  request: RequestState,
  aliasOfCell: Map<string, string>,
  knownAliases: ReadonlySet<string>,
): string | null {
  if (request.host_id && request.instance_id) {
    const alias = aliasOfCell.get(`${request.host_id}:${request.instance_id}`);
    if (alias) return alias;
  }
  for (const name of [request.resolved_model, request.model]) {
    if (name && knownAliases.has(name)) return name;
  }
  return null;
}

/**
 * Every node and edge on a path through `nodeId`, in both directions, so
 * clicking any box answers "what feeds this, and where does it go".
 */
export function traceThrough(graph: FlowGraph, nodeId: string): { nodes: Set<string>; edges: Set<string> } {
  const nodes = new Set<string>([nodeId]);
  const edges = new Set<string>();

  const walk = (direction: 'up' | 'down') => {
    const seen = new Set([nodeId]);
    const frontier = [nodeId];
    while (frontier.length > 0) {
      const current = frontier.pop()!;
      for (const edge of graph.edges) {
        const from = direction === 'down' ? edge.source : edge.target;
        const to = direction === 'down' ? edge.target : edge.source;
        if (from !== current) continue;
        edges.add(edge.id);
        if (seen.has(to)) continue;
        seen.add(to);
        nodes.add(to);
        frontier.push(to);
      }
    }
  };

  walk('down');
  walk('up');
  return { nodes, edges };
}

/** The hops one request occupies, for highlighting a ticker entry. */
export function traceRequest(
  graph: FlowGraph,
  request: RequestState,
  alias: string | null,
): { nodes: Set<string>; edges: Set<string> } {
  const path: string[] = [];
  if (request.endpoint_id) path.push(endpointNodeId(request.endpoint_id));
  path.push(GATEWAY_NODE_ID);
  if (alias) {
    path.push(modelNodeId(alias));
    if (request.host_id) path.push(hostNodeId(alias, request.host_id));
  }

  const known = new Set(graph.nodes.map((node) => node.id));
  const nodes = new Set(path.filter((id) => known.has(id)));
  const edges = new Set<string>();
  for (let i = 0; i < path.length - 1; i += 1) {
    const edge = graph.edges.find((candidate) => candidate.source === path[i] && candidate.target === path[i + 1]);
    if (edge) edges.add(edge.id);
  }
  return { nodes, edges };
}

/** Which model a live request belongs to, for tracing and auto-expansion. */
export function aliasOfRequest(graph: FlowGraph, request: RequestState): string | null {
  return aliasFor(request, graph.aliasByInstance, new Set(graph.aliases));
}
