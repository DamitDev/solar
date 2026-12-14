import type { LogMessage, ModelUserCount, RoutingState } from '@/api/types';
import type { InstanceStateData, RequestState } from '@/hooks/eventStream/useEventStream';
import type { DispatchContext, RegisteredHandler } from './types';

export const handleLog: RegisteredHandler = (event, ctx) => {
  const h = ctx.handlersRef.current;
  if (event.host_id && event.instance_id && event.data) {
    const key = `${event.host_id}:${event.instance_id}`;
    const logMsg: LogMessage = {
      seq: event.data.seq,
      timestamp: event.timestamp || new Date().toISOString(),
      line: event.data.line,
    };
    ctx.setLogs((prev) => {
      const newMap = new Map(prev);
      const existing = newMap.get(key) || [];
      // Keep last 1000 logs
      const updated = [...existing, logMsg].slice(-1000);
      newMap.set(key, updated);
      return newMap;
    });
    h.onLog?.(event.host_id, event.instance_id, event.data);
  }
};

export const handleInstanceState: RegisteredHandler = (event, ctx) => {
  const h = ctx.handlersRef.current;
  // Dropped while awaiting the authoritative snapshot; the snapshot
  // provides the reset base and raced deltas would corrupt it.
  if (ctx.awaitingSnapshotRef.current) return;
  if (event.host_id && event.instance_id && event.data) {
    const key = `${event.host_id}:${event.instance_id}`;
    ctx.setInstanceStates((prev) => {
      const newMap = new Map(prev);
      newMap.set(key, { ...event.data, reported_at: event.timestamp, received_at: Date.now() });
      return newMap;
    });
    h.onInstanceState?.(event.host_id, event.instance_id, event.data);
  }
};

/**
 * Reset the routing view to the authoritative server snapshot.
 *
 * Exported so every path that can deliver one — the `routing_snapshot` WS
 * event, the watchdog's `request_snapshot` reply, and the REST fallback —
 * converges through the same reset. That reset is also what disarms the delta
 * gate: a late snapshot still beats a page stuck on a stale base, and the
 * wholesale replace makes the result idempotent.
 */
export function applyRoutingSnapshot(snap: RoutingState, ctx: DispatchContext): void {
  const requestMap: Map<string, RequestState> = (snap.active_requests ?? []).reduce((acc, r) => {
    acc.set(r.request_id, {
      request_id: r.request_id,
      model: r.model ?? undefined,
      resolved_model: r.resolved_model ?? undefined,
      endpoint: r.endpoint ?? undefined,
      endpoint_id: r.endpoint_id ?? undefined,
      host_id: r.host_id ?? undefined,
      host_name: r.host_name ?? undefined,
      instance_id: r.instance_id ?? undefined,
      timestamp: r.timestamp ?? new Date().toISOString(),
      // null is "management traffic", absent is "this control plane does not
      // report identity": collapsing both to undefined made a mixed-version
      // rollout label every request as management traffic.
      api_key_id: r.api_key_id,
      api_key_name: r.api_key_name,
      status: r.status === 'queued' ? 'pending' : 'processing',
    });
    return acc;
  }, new Map());
  // A snapshot built before a request finished would otherwise put it back as
  // processing for a full interval, so it may not resurrect a request the
  // client already saw finish: drop the id from the incoming map.
  //
  // The same race runs the other way for a request that starts while the server
  // is reading the registry: the delta is applied first, then the older payload
  // replaces the map and the request vanishes from the ticker and the graph
  // until its next event. The server stamps `generated_at` before those reads,
  // so a still-active request the client holds whose own timestamp is newer
  // than the stamp is known not to be covered here and is carried over. A
  // client-only ghost then survives at most one interval, which the bounded
  // reconciliation allows.
  const generatedAt = Date.parse(snap.generated_at ?? '');
  ctx.setRequests((prev) => {
    for (const [requestId, request] of prev) {
      if ((request.status === 'success' || request.status === 'error') && requestMap.has(requestId)) {
        requestMap.delete(requestId);
      }
    }
    if (Number.isFinite(generatedAt)) {
      for (const [requestId, request] of prev) {
        if (requestMap.has(requestId)) continue;
        if (request.status === 'success' || request.status === 'error' || request.removing) continue;
        const started = Date.parse(request.timestamp);
        if (Number.isFinite(started) && started > generatedAt) {
          requestMap.set(requestId, request);
        }
      }
    }
    return requestMap;
  });

  const states: Map<string, InstanceStateData> = (snap.instance_states ?? []).reduce((acc, s) => {
    acc.set(`${s.host_id}:${s.instance_id}`, { ...s.data, reported_at: s.timestamp, received_at: Date.now() });
    return acc;
  }, new Map());
  ctx.setInstanceStates(() => states);

  if (Array.isArray(snap.endpoints)) {
    // Null means the server could not read the endpoint table; keep the list
    // the client already holds instead of clearing the column.
    const endpoints = snap.endpoints;
    ctx.setEndpoints(() => endpoints);
  }
  ctx.setAggregates(snap.aggregates ?? null);
  // Counts ride in the snapshot, so a fresh or reconnecting client starts with
  // cluster-wide numbers instead of zero.
  ctx.setConcurrency(snap.aggregates?.by_model_user ?? {});
  // One freshness rule for instance state: the server advertises the window and
  // the client ages deltas with it. A payload without it (older control) leaves
  // the current value in place rather than inventing a second rule.
  if (typeof snap.instance_state_stale_after_s === 'number') {
    ctx.setInstanceStateStaleMs(snap.instance_state_stale_after_s * 1000);
  }
  ctx.awaitingSnapshotRef.current = false;
}

export const handleRoutingSnapshot: RegisteredHandler = (event, ctx) => {
  const h = ctx.handlersRef.current;
  if (!event.data) return;
  const snap = event.data as RoutingState;
  applyRoutingSnapshot(snap, ctx);
  h.onRoutingSnapshot?.(snap);
  ctx.snapshotListenersRef.current.forEach((listener) => listener(snap));
};

/**
 * Per-model/per-user in-flight counts.
 *
 * Absolute state recomputed server-side from the shared registry, so applying
 * it is idempotent; the browser never derives these numbers from its own Map.
 */
export const handleRoutingConcurrency: RegisteredHandler = (event, ctx) => {
  const byModelUser = event.data?.by_model_user as Record<string, ModelUserCount[]> | undefined;
  if (!byModelUser || typeof byModelUser !== 'object') return;
  ctx.setConcurrency(byModelUser);
};
