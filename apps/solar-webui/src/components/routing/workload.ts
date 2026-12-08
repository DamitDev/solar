/**
 * Derives the routing page's view model from live topology and request state.
 *
 * Kept free of React so the load arithmetic can be tested directly -- the
 * previous graph mixed this with absolute node positioning, which is what made
 * it both untestable and prone to overlap.
 */

import {
  HostStatus,
  HostWithInstances,
  Instance,
  InstanceStatus,
  DEFAULT_INSTANCE_STATE_STALE_MS,
  ModelUserCount,
  getModelCategory,
  RoutingState,
  RoutingStateAggregates,
} from '@/api/types';
import { InstanceStateData, RequestState } from '@/hooks/eventStream/useEventStream';

/** Statuses that mean a request is still occupying capacity. */
const ACTIVE_STATUSES: ReadonlySet<RequestState['status']> = new Set(['pending', 'routed', 'processing']);

/**
 * Display label for the API key that started a request.
 *
 * The registry stores the identity the gateway authenticated. `null` is
 * management traffic — no key, a real bucket — while `undefined` means the
 * value never arrived (a WebUI newer than its control plane, or a request
 * seeded before the field existed). Rendering the second case as "management
 * key" states the opposite of the truth, so it gets its own label.
 */
export function apiKeyLabel(apiKeyId?: string | null, apiKeyName?: string | null): string {
  if (apiKeyName) return apiKeyName;
  if (apiKeyId) return apiKeyId.slice(0, 8);
  if (apiKeyId === null || apiKeyName === null) return 'management key';
  return 'unknown key';
}

/**
 * Per-model, per-user in-flight counts, straight from the server's snapshot.
 *
 * The browser never tallies its own request Map for this: that Map only holds
 * the requests this tab has seen, while the count is cluster-wide and comes
 * from the shared registry.
 */
export function modelUsers(
  concurrency: Record<string, ModelUserCount[]> | null | undefined,
  alias: string,
): ModelUserCount[] {
  return concurrency?.[alias] ?? [];
}

/**
 * Whether an instance state reported by the fleet is still current.
 *
 * Aged from the state's own `timestamp` when the fleet reported one, because
 * that is what the server measures too; `received_at` only covers payloads
 * without a timestamp. Ageing from receipt instead would restart the window on
 * every snapshot, so a state could live almost twice the advertised cut.
 */
export function isCurrentState(
  state: InstanceStateData | null | undefined,
  now: number = Date.now(),
  staleMs: number = DEFAULT_INSTANCE_STATE_STALE_MS,
): boolean {
  const reported = state?.reported_at ? Date.parse(state.reported_at) : Number.NaN;
  const stamped = Number.isFinite(reported) ? reported : state?.received_at;
  if (!stamped) return true;
  return now - stamped <= staleMs;
}

export function isActiveRequest(request: RequestState): boolean {
  return ACTIVE_STATUSES.has(request.status) && !request.removing;
}

export interface InstanceCell {
  key: string;
  instanceId: string;
  hostId: string;
  hostName: string;
  hostStatus: HostStatus;
  alias: string;
  model: string;
  category: string;
  status: InstanceStatus;
  /** Requests routed here and not yet finished. */
  inFlight: number;
  state: InstanceStateData | null;
}

export function instanceAlias(instance: Instance): string {
  return instance.config?.alias || modelOf(instance) || instance.id;
}

/** Best available model identity across the backend-specific config shapes. */
export function modelOf(instance: Instance): string {
  const config = instance.config as { model?: string; model_id?: string } | undefined;
  return config?.model || config?.model_id || '';
}

export function cellKey(hostId: string, instanceId: string): string {
  return `${hostId}:${instanceId}`;
}

interface BuildOptions {
  hosts: HostWithInstances[];
  getInstanceState: (hostId: string, instanceId: string) => InstanceStateData | null | undefined;
  /** Server-computed "host:instance" -> in-flight counts, authoritative for the
   * cell load bars. */
  aggregates: RoutingStateAggregates;
  /** Substring match over instance alias, model, and host name. */
  search?: string;
  /** Drop instances that are not running. */
  runningOnly?: boolean;
}

export const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });

/**
 * Every instance the current filters keep, flattened and sorted by name so the
 * picture stays stable as requests come and go -- a view that reorders itself
 * under load is unreadable.
 */
export function buildCells({
  hosts,
  getInstanceState,
  aggregates,
  search = '',
  runningOnly = false,
}: BuildOptions): InstanceCell[] {
  const inFlight = new Map(Object.entries(aggregates.by_instance));
  const terms = search.toLowerCase().split(/\s+/).filter(Boolean);
  const cells: InstanceCell[] = [];

  for (const host of hosts) {
    for (const instance of host.instances ?? []) {
      if (runningOnly && instance.status !== 'running') continue;

      const alias = instanceAlias(instance);
      const model = modelOf(instance) || alias;
      if (terms.length) {
        const haystack = `${alias} ${model} ${host.name}`.toLowerCase();
        if (!terms.every((term) => haystack.includes(term))) continue;
      }

      cells.push({
        key: cellKey(host.id, instance.id),
        instanceId: instance.id,
        hostId: host.id,
        hostName: host.name,
        hostStatus: host.status,
        alias,
        model,
        category: instance.config ? getModelCategory(instance.config) : 'generation',
        status: instance.status,
        inFlight: inFlight.get(cellKey(host.id, instance.id)) ?? 0,
        state: getInstanceState(host.id, instance.id) ?? null,
      });
    }
  }

  return cells.sort((a, b) => collator.compare(a.alias, b.alias) || collator.compare(a.hostName, b.hostName));
}

export interface FlowTotals {
  endpoints: number;
  pending: number;
  processing: number;
  hostsOnline: number;
  hostsTotal: number;
  instancesRunning: number;
  instancesTotal: number;
}

/** The always-same-size header numbers, independent of fleet size. */
export function summarizeFlow(
  hosts: HostWithInstances[],
  endpointCount: number,
  aggregates: RoutingStateAggregates,
): FlowTotals {
  const { queued, processing } = aggregates;
  let instancesRunning = 0;
  let instancesTotal = 0;
  for (const host of hosts) {
    for (const instance of host.instances ?? []) {
      instancesTotal += 1;
      if (instance.status === 'running') instancesRunning += 1;
    }
  }

  return {
    endpoints: endpointCount,
    pending: queued,
    processing,
    hostsOnline: hosts.filter((h) => h.status === 'online').length,
    hostsTotal: hosts.length,
    instancesRunning,
    instancesTotal,
  };
}

/**
 * In-flight requests, newest first, capped.
 *
 * Traffic, not topology: under load the map turns over faster than anyone can
 * read, so the list is bounded. Failures are not this page's business — they
 * live on /gateway's Errors & Reroutes panel — so only live work is listed.
 */
export function tickerRequests(requests: Iterable<RequestState>, limit = 40): RequestState[] {
  return [...requests]
    .filter((r) => isActiveRequest(r))
    .sort((a, b) => (b.timestamp ?? '').localeCompare(a.timestamp ?? ''))
    .slice(0, limit);
}

/**
 * Maps a server routing snapshot's active requests onto the client request Map.
 *
 * The REST fallback reuses the exact same mapping the WS `routing_snapshot`
 * handler applies, so a disconnected client sees the same view it
 * would over a healthy socket. `queued` becomes `pending` (not yet routed);
 * `processing` is kept as-is.
 */
export function snapshotRequests(snapshot: RoutingState | null): Map<string, RequestState> {
  if (!snapshot) return new Map();
  return (snapshot.active_requests ?? []).reduce((acc, r) => {
    acc.set(r.request_id, {
      request_id: r.request_id,
      model: r.model ?? undefined,
      resolved_model: r.resolved_model ?? undefined,
      endpoint: r.endpoint ?? undefined,
      endpoint_id: r.endpoint_id ?? undefined,
      host_id: r.host_id ?? undefined,
      host_name: r.host_name ?? undefined,
      instance_id: r.instance_id ?? undefined,
      api_key_id: r.api_key_id ?? undefined,
      api_key_name: r.api_key_name ?? undefined,
      timestamp: r.timestamp ?? new Date().toISOString(),
      status: r.status === 'queued' ? 'pending' : 'processing',
    });
    return acc;
  }, new Map<string, RequestState>());
}

/** Maps a server routing snapshot's instance states onto the `host:instance` Map. */
export function snapshotInstanceStates(snapshot: RoutingState | null): Map<string, InstanceStateData> {
  if (!snapshot) return new Map();
  const receivedAt = Date.now();
  return (snapshot.instance_states ?? []).reduce((acc, s) => {
    acc.set(`${s.host_id}:${s.instance_id}`, {
      ...s.data,
      reported_at: s.timestamp ?? undefined,
      received_at: receivedAt,
    });
    return acc;
  }, new Map<string, InstanceStateData>());
}

/** Fraction of the instance's slots in use, for the cell's load bar. */
export function loadFraction(cell: InstanceCell): number {
  if (cell.status !== 'running') return 0;
  const slots = cell.state?.active_slots ?? 0;
  const load = Math.max(slots, cell.inFlight);
  if (load === 0) return cell.state?.busy ? 0.15 : 0;
  return Math.min(1, load / 4);
}

export function phaseLabel(cell: InstanceCell): string | null {
  const state = cell.state;
  if (!state || cell.status !== 'running') return null;
  if (state.phase === 'prefill' && state.prefill_progress != null) {
    return `prefill ${Math.round(state.prefill_progress * 100)}%`;
  }
  // decode_tps is a live measurement, meaningful only while the instance is
  // decoding. Hosts keep the last value in the state they report after the
  // queue drains (the engine's final stats window), and the routing snapshot
  // serves that state verbatim on (re)connect -- so an idle instance must
  // fall through to its phase instead of showing a dead throughput number.
  if (state.busy && state.decode_tps != null) return `${state.decode_tps.toFixed(0)} tok/s`;
  if (state.phase) return state.phase;
  return state.busy ? 'busy' : null;
}
