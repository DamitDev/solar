/**
 * useEventStream - Socket.IO hook for solar-webui
 *
 * This hook provides a Socket.IO connection to solar-control's /webui namespace,
 * which streams all events:
 * - host_status: Host online/offline status changes
 * - initial_status: Initial status of all hosts on connect
 * - log: Instance log messages from hosts
 * - instance_state: Instance runtime state updates from hosts
 * - request_start, request_routed, request_success, request_error, request_reroute: Routing events
 * - routing_snapshot: Authoritative fleet state on connect (requests, instance
 *   states, endpoints) that resets and seeds the routing view before deltas flow
 * - gateway_request: Completed request summaries (filterable)
 * - filter_status: Current filter configuration acknowledgement
 */

import { useEffect, useRef, useState, useCallback, useMemo } from 'react';
import { io, Socket } from 'socket.io-client';
import solarClient from '@/api/client';
import { buildRegistry } from '@/hooks/eventStream/eventHandlers/registry';
import { applyRoutingSnapshot } from '@/hooks/eventStream/eventHandlers/instanceState';
import type { DispatchContext, RegisteredHandler } from '@/hooks/eventStream/eventHandlers/types';
import {
  ApiEndpoint,
  ApiKey,
  DEFAULT_INSTANCE_STATE_STALE_MS,
  MemoryInfo,
  LogMessage,
  ModelUserCount,
  PendingHost,
  Intent,
  ActiveJobSummary,
  DrainState,
  InstanceStateData,
  RoutingState,
  RoutingStateAggregates,
  GatewayRequestSummary,
} from '@/api/types';

// Wire shapes describing the shared server contract live once in @/api/types
// (REST client and this WS client code against the same schema, so they cannot
// drift). Re-exported here so existing consumers can keep importing from this
// module unchanged.
export type { InstanceStateData, RoutingState, RoutingStateAggregates, GatewayRequestSummary } from '@/api/types';

// Event type definitions
export type WSMessageType =
  | 'initial_status'
  | 'routing_snapshot'
  | 'routing_concurrency'
  | 'host_status'
  | 'host_pending'
  | 'host_pending_removed'
  | 'instances_update'
  | 'log'
  | 'instance_state'
  | 'host_health'
  | 'request_start'
  | 'request_routed'
  | 'request_success'
  | 'request_error'
  | 'request_reroute'
  | 'gateway_request'
  | 'filter_status'
  | 'intent_update'
  | 'intent_removed'
  | 'pull_progress'
  | 'endpoints_update'
  | 'api_keys_update'
  | 'keepalive';

// Pull-progress utilities/types live in eventHandlers/pullProgress.ts (this
// module re-exports them so consumers keep importing from here).
import type { PullProgressEvent } from '@/hooks/eventStream/eventHandlers/pullProgress';
export type { PullProgressData, PullProgressEvent } from '@/hooks/eventStream/eventHandlers/pullProgress';
export {
  PULL_PHASE_LABELS,
  PULL_PROGRESS_TERMINAL_GRACE_MS,
  PULL_PROGRESS_STALE_MS,
  isTerminalPullPhase,
  prunePullProgress,
} from '@/hooks/eventStream/eventHandlers/pullProgress';

export interface InstanceSummary {
  id: string;
  alias?: string;
  status: string;
  port?: number;
  backend_type?: string;
  supported_endpoints?: string[];
}

export interface HostStatusData {
  host_id: string;
  name?: string;
  status: 'online' | 'offline' | 'error';
  /** Drain lifecycle (S-043) — orthogonal to status, which is reachability. */
  drain_state?: DrainState | null;
  url?: string;
  memory?: MemoryInfo;
  gpu_type?: string;
  roles?: string[];
  disk_total_gb?: number;
  disk_used_gb?: number;
  disk_available_gb?: number;
  memory_available_gb?: number;
  version?: string;
  connected?: boolean;
  last_seen?: string;
  timestamp?: string;
  active_jobs?: ActiveJobSummary[];
}

export interface LogEventData {
  seq: number;
  line: string;
  level?: string;
}

export interface RoutingEventData {
  request_id: string;
  model?: string;
  resolved_model?: string;
  endpoint?: string;
  endpoint_id?: string;
  /** API key identity, present on request_start (null for management traffic). */
  api_key_id?: string | null;
  api_key_name?: string | null;
  host_id?: string;
  host_name?: string;
  instance_id?: string;
  instance_url?: string;
  error_message?: string;
  duration?: number;
  timestamp: string;
  stream?: boolean;
  client_ip?: string;
  attempt?: number;
  prompt_tokens?: number;
  completion_tokens?: number;
  total_tokens?: number;
  decode_tps?: number;
}

// Gateway filter configuration
export interface GatewayFilter {
  status: string; // all, success, error, missed
  request_type: string; // all, chat, completion, embedding, classification
  model?: string | null;
  host_id?: string | null;
  endpoint_id?: string | null;
}

export interface WSEvent {
  type: WSMessageType;
  host_id?: string;
  host_name?: string;
  instance_id?: string;
  timestamp?: string;
  data?: any;
  filter?: GatewayFilter;
}

export interface RequestState {
  request_id: string;
  model?: string;
  resolved_model?: string;
  endpoint?: string;
  endpoint_id?: string;
  host_id?: string;
  host_name?: string;
  instance_id?: string;
  instance_url?: string;
  status: 'pending' | 'routed' | 'processing' | 'success' | 'error';
  error_message?: string;
  duration?: number;
  timestamp: string;
  stream?: boolean;
  client_ip?: string;
  /** API key that started the request: null means management traffic, absent
   *  means the control plane did not report an identity at all. */
  api_key_id?: string | null;
  api_key_name?: string | null;
  removing?: boolean;
}

// Event handlers interface
export interface EventHandlers {
  onHostStatus?: (data: HostStatusData) => void;
  onInitialStatus?: (hosts: HostStatusData[]) => void;
  onLog?: (hostId: string, instanceId: string, data: LogEventData) => void;
  onInstanceState?: (hostId: string, instanceId: string, data: InstanceStateData) => void;
  onRoutingEvent?: (type: WSMessageType, data: RoutingEventData) => void;
  onRoutingSnapshot?: (snapshot: RoutingState) => void;
  onGatewayRequest?: (data: GatewayRequestSummary) => void;
  onFilterStatus?: (filter: GatewayFilter) => void;
  onIntentUpdate?: (intent: Intent) => void;
  onIntentRemoved?: (id: string, alias: string) => void;
}

const DEFAULT_FILTER: GatewayFilter = {
  status: 'all',
  request_type: 'all',
  model: null,
  host_id: null,
  endpoint_id: null,
};

/**
 * How long the client waits for the connect-time snapshot before asking for a
 * fresh one, and then before falling back to REST. Long enough not to race a
 * slow snapshot on a busy fleet, short enough to repair a lost one promptly.
 */
const SNAPSHOT_WATCHDOG_MS = 30_000;

export function useEventStream(handlers: EventHandlers = {}) {
  const [isConnected, setIsConnected] = useState(false);
  const [hosts, setHosts] = useState<Map<string, HostStatusData>>(new Map());
  const [pendingHosts, setPendingHosts] = useState<Map<string, PendingHost>>(new Map());
  const [hostInstances, setHostInstances] = useState<Map<string, InstanceSummary[]>>(new Map());
  const [requests, setRequests] = useState<Map<string, RequestState>>(new Map());
  const [instanceStates, setInstanceStates] = useState<Map<string, InstanceStateData>>(new Map());
  const [logs, setLogs] = useState<Map<string, LogMessage[]>>(new Map());
  const [gatewayRequests, setGatewayRequests] = useState<GatewayRequestSummary[]>([]);
  const [gatewayFilter, setGatewayFilter] = useState<GatewayFilter>(DEFAULT_FILTER);
  const [intents, setIntents] = useState<Map<string, Intent>>(new Map());
  // C4: latest pull progress per "{host_id}|{source_uri}".
  const [pullProgress, setPullProgress] = useState<Map<string, PullProgressEvent>>(new Map());
  // C5: multi-tenant API endpoint records, event-driven (endpoints_update).
  const [endpoints, setEndpoints] = useState<ApiEndpoint[]>([]);
  // API key records, event-driven (api_keys_update; cascades on
  // endpoint delete arrive as a list refresh from the same endpoint).
  const [apiKeys, setApiKeys] = useState<ApiKey[]>([]);
  // Server-computed routing aggregates: the authoritative source for the routing
  // view's load bars and totals, so they stay consistent fleet-wide instead of
  // being re-derived from the transient client Map.
  const [aggregates, setAggregates] = useState<RoutingStateAggregates | null>(null);
  // Cluster-wide in-flight counts per model and API key, pushed by the server as
  // absolute state. The routing page renders these instead of counting the
  // browser's own request Map, which is only ever a partial view.
  const [concurrency, setConcurrency] = useState<Record<string, ModelUserCount[]>>({});
  // Stamp of the newest count state applied (snapshot or event), so a delayed
  // payload cannot replace a newer one. A plain ref: it never renders.
  const concurrencyStampRef = useRef(0);
  // One freshness rule for instance state, owned by the server and advertised
  // in every snapshot; the client only ages local deltas with it.
  const [instanceStateStaleMs, setInstanceStateStaleMs] = useState<number>(DEFAULT_INSTANCE_STATE_STALE_MS);

  const socketRef = useRef<Socket | null>(null);
  const handlersRef = useRef(handlers);
  const gatewayFilterRef = useRef(gatewayFilter);
  // While true, request_*/instance_state deltas are gated until the
  // authoritative routing_snapshot arrives (a delta that races the connect can
  // otherwise land on a stale base and be lost or double-applied). Armed until
  // the first snapshot lands and re-armed on disconnect; the snapshot itself
  // disarms it. `connect` must not touch it — the server can deliver the
  // snapshot before this client's connect event fires.
  const awaitingSnapshotRef = useRef(true);
  // Consumers that react to a freshly-applied authoritative snapshot (e.g. the
  // Routing page backs the ticker with recent terminal events after one lands).
  const snapshotListenersRef = useRef<Set<(snapshot: RoutingState) => void>>(new Set());

  // Keep refs updated
  useEffect(() => {
    handlersRef.current = handlers;
  }, [handlers]);
  useEffect(() => {
    gatewayFilterRef.current = gatewayFilter;
  }, [gatewayFilter]);

  const updateRequest = useCallback((requestId: string, updates: Partial<RequestState>) => {
    setRequests((prev) => {
      const newMap = new Map(prev);
      const existing = newMap.get(requestId);
      if (existing) {
        newMap.set(requestId, { ...existing, ...updates });
      } else {
        newMap.set(requestId, {
          request_id: requestId,
          status: 'pending',
          timestamp: new Date().toISOString(),
          ...updates,
        } as RequestState);
      }
      return newMap;
    });
  }, []);

  const removeRequest = useCallback((requestId: string) => {
    setRequests((prev) => {
      const newMap = new Map(prev);
      const existing = newMap.get(requestId);
      if (existing) {
        newMap.set(requestId, { ...existing, removing: true });
      }
      return newMap;
    });

    setTimeout(() => {
      setRequests((prev) => {
        const newMap = new Map(prev);
        newMap.delete(requestId);
        return newMap;
      });
    }, 350);
  }, []);

  // ---- event handler registry -------------------------------------------------
  // Each WS event type is a single registered handler instead of a growing
  // switch branch. Built-ins live in this module's sibling eventHandlers/ dir
  // and are seeded once into the registry; consumers can extend or override it
  // via the public registerHandler without editing the dispatch.
  const registryRef = useRef<Partial<Record<WSMessageType, RegisteredHandler>>>({});

  const registerHandler = useCallback((type: WSMessageType, handler: (event: WSEvent) => void) => {
    registryRef.current[type] = (event) => handler(event);
  }, []);

  /**
   * Subscribe to fresh authoritative snapshots. `handleRoutingSnapshot` runs
   * these after applying a snapshot, so any consumer that needs the same base
   * the view just reset to can react without re-parsing the event. Nothing in
   * the Routing page uses it today (the ticker reads the request Map); it is
   * kept because it is part of the context's public surface. Returns an
   * unsubscribe that drops the listener.
   */
  const registerRoutingSnapshotHandler = useCallback((listener: (snapshot: RoutingState) => void) => {
    snapshotListenersRef.current.add(listener);
    return () => {
      snapshotListenersRef.current.delete(listener);
    };
  }, []);

  // A context bundling every stable React value the handlers touch (state
  // setters, refs, and the stable updateRequest/removeRequest callbacks), all
  // of which keep the same identity across renders. Building it once means the
  // built-in registry never needs rebuilding.
  const ctx: DispatchContext = useMemo(
    () => ({
      setHosts,
      setPendingHosts,
      setHostInstances,
      setRequests,
      setInstanceStates,
      setLogs,
      setGatewayRequests,
      setGatewayFilter,
      setIntents,
      setPullProgress,
      setEndpoints,
      setApiKeys,
      setAggregates,
      setConcurrency,
      concurrencyStampRef,
      setInstanceStateStaleMs,
      awaitingSnapshotRef,
      gatewayFilterRef,
      handlersRef,
      snapshotListenersRef,
      updateRequest,
      removeRequest,
    }),
    [updateRequest, removeRequest],
  );

  // Seed the built-in handlers once on mount. Mutation (Object.assign) keeps
  // the same ref object alive so later registerHandler overrides persist.
  useEffect(() => {
    Object.assign(registryRef.current, buildRegistry());
  }, []);

  const handleEvent = useCallback(
    (event: WSEvent) => {
      // Dispatch through the registry; unregistered types fall back to a no-op.
      registryRef.current[event.type]?.(event, ctx);
    },
    [ctx],
  );
  const setFilter = useCallback((filter: Partial<GatewayFilter>) => {
    setGatewayFilter((prevFilter) => {
      return { ...prevFilter, ...filter };
    });

    const merged = { ...gatewayFilterRef.current, ...filter };
    const socket = socketRef.current;
    if (socket?.connected) {
      socket.emit('set_filter', merged);
    }
  }, []);

  // Clear gateway requests (when filter changes)
  const clearGatewayRequests = useCallback(() => {
    setGatewayRequests([]);
  }, []);

  useEffect(() => {
    let socket: Socket | null = null;
    let disposeWatchdog: (() => void) | undefined;

    const connect = () => {
      const baseUrl = solarClient.getControlSocketIOUrl();
      const path = solarClient.getSocketIOPath();
      const apiKey = solarClient.getManagementApiKey();

      if (!baseUrl) {
        console.warn('EventStream: No base URL for Socket.IO');
        return;
      }

      const urlWithNamespace = baseUrl.replace(/\/$/, '') + '/webui';
      console.log('EventStream: Connecting to', urlWithNamespace, 'path:', path, 'hasAuth:', !!apiKey);

      const opts: any = {
        path,
        transports: ['websocket'],
        autoConnect: true,
      };
      if (apiKey) {
        opts.auth = { api_key: apiKey };
      }

      socket = io(urlWithNamespace, opts);

      socketRef.current = socket;
      const webuiSocket = socket;

      // The delta gate holds until a snapshot lands. If the connect-time
      // snapshot never arrives (dropped frame, server hiccup), ask for one and
      // then fall back to REST — either path applies the same reset and
      // disarms the gate, so the page cannot sit on a stale base forever.
      let watchdog: ReturnType<typeof setInterval> | undefined;
      let misses = 0;
      const stopWatchdog = () => {
        if (watchdog !== undefined) {
          clearInterval(watchdog);
          watchdog = undefined;
        }
      };
      const startWatchdog = () => {
        stopWatchdog();
        misses = 0;
        watchdog = setInterval(() => {
          if (!awaitingSnapshotRef.current) {
            stopWatchdog();
            return;
          }
          misses += 1;
          if (misses === 1) {
            console.warn('EventStream: no snapshot yet, requesting one');
            webuiSocket.emit('request_snapshot');
            return;
          }
          solarClient
            .getRoutingState()
            .then((snap) => {
              // The gate can disarm while this request is in flight: the WS
              // snapshot may land first (or the socket may reconnect and
              // deliver one). Applying this older reply then would replace the
              // newer base, so a reply the gate no longer wants is dropped.
              if (!awaitingSnapshotRef.current) return;
              applyRoutingSnapshot(snap, ctx);
            })
            .catch((err) => {
              console.warn('EventStream: snapshot fallback failed', err);
            });
        }, SNAPSHOT_WATCHDOG_MS);
      };
      disposeWatchdog = stopWatchdog;

      webuiSocket.on('connect', () => {
        console.log('EventStream: Connected');
        setIsConnected(true);
        // No wipe or re-gating here: the server can deliver the snapshot
        // before this `connect` event fires, and the snapshot
        // wholesale-replaces requests, instance states, endpoints, and
        // aggregates itself.
        startWatchdog();
      });

      webuiSocket.on('disconnect', (reason) => {
        console.log('EventStream: Disconnected', reason);
        setIsConnected(false);
        stopWatchdog();
        // From here until the fresh snapshot lands on the next connection the
        // local state is a stale base — gate the deltas again.
        awaitingSnapshotRef.current = true;
      });

      webuiSocket.on('connect_error', (err) => {
        console.error('EventStream: Connection error', err.message);
        setIsConnected(false);
      });

      // Map Socket.IO events (emitted by event name) to WSEvent format for handleEvent
      const bindEvent = (eventName: string, toWSEvent: (payload: any) => WSEvent) => {
        webuiSocket.on(eventName, (payload: any) => {
          handleEvent(toWSEvent(payload));
        });
      };

      bindEvent('initial_status', (payload) => ({ type: 'initial_status', data: payload }));
      bindEvent('routing_snapshot', (payload) => ({ type: 'routing_snapshot', data: payload }));
      bindEvent('routing_concurrency', (payload) => ({ type: 'routing_concurrency', data: payload }));
      bindEvent('host_status', (payload) => ({ type: 'host_status', data: payload }));
      bindEvent('host_pending', (payload) => ({ type: 'host_pending', data: payload }));
      bindEvent('host_pending_removed', (payload) => ({ type: 'host_pending_removed', data: payload }));
      bindEvent('instances_update', (payload) => ({ type: 'instances_update', data: payload }));
      bindEvent('host_health', (payload) => {
        const raw = payload?.data ?? payload;
        return {
          type: 'host_health',
          host_id: payload?.host_id,
          data: {
            ...raw,
            ...(payload?.memory && { memory: payload.memory }),
            ...(payload?.disk_total_gb != null && { disk_total_gb: payload.disk_total_gb }),
            ...(payload?.disk_used_gb != null && { disk_used_gb: payload.disk_used_gb }),
            ...(payload?.disk_available_gb != null && { disk_available_gb: payload.disk_available_gb }),
            ...(payload?.memory_available_gb != null && { memory_available_gb: payload.memory_available_gb }),
          },
        };
      });
      bindEvent('instance_state', (payload) => ({
        type: 'instance_state',
        host_id: payload?.host_id,
        instance_id: payload?.instance_id,
        timestamp: payload?.timestamp,
        data: payload?.data ?? payload,
      }));
      bindEvent('log', (payload) => ({
        type: 'log',
        host_id: payload?.host_id,
        instance_id: payload?.instance_id,
        timestamp: payload?.timestamp,
        data: payload?.data ?? payload,
      }));
      bindEvent('request_start', (payload) => ({ type: 'request_start', data: payload }));
      bindEvent('request_routed', (payload) => ({ type: 'request_routed', data: payload }));
      bindEvent('request_success', (payload) => ({ type: 'request_success', data: payload }));
      bindEvent('request_error', (payload) => ({ type: 'request_error', data: payload }));
      bindEvent('request_reroute', (payload) => ({ type: 'request_reroute', data: payload }));
      bindEvent('gateway_request', (payload) => ({ type: 'gateway_request', data: payload }));
      bindEvent('filter_status', (payload) => ({
        type: 'filter_status',
        filter: payload?.filter ?? payload,
      }));
      bindEvent('intent_update', (payload) => ({ type: 'intent_update', data: payload }));
      bindEvent('intent_removed', (payload) => ({ type: 'intent_removed', data: payload }));
      bindEvent('pull_progress', (payload) => ({
        type: 'pull_progress',
        host_id: payload?.host_id,
        host_name: payload?.host_name,
        timestamp: payload?.timestamp,
        data: payload?.data ?? payload,
      }));
      bindEvent('endpoints_update', (payload) => ({ type: 'endpoints_update', data: payload }));
      bindEvent('api_keys_update', (payload) => ({ type: 'api_keys_update', data: payload }));
    };

    connect();

    return () => {
      disposeWatchdog?.();
      if (socket) {
        socket.disconnect();
        socket.removeAllListeners();
      }
      socketRef.current = null;
    };
  }, [handleEvent, ctx]);

  // Helper to get logs for a specific instance
  const getInstanceLogs = useCallback(
    (hostId: string, instanceId: string): LogMessage[] => {
      return logs.get(`${hostId}:${instanceId}`) || [];
    },
    [logs],
  );

  // Helper to get state for a specific instance
  const getInstanceState = useCallback(
    (hostId: string, instanceId: string): InstanceStateData | undefined => {
      return instanceStates.get(`${hostId}:${instanceId}`);
    },
    [instanceStates],
  );

  // Helper to clear logs for an instance
  const clearInstanceLogs = useCallback((hostId: string, instanceId: string) => {
    setLogs((prev) => {
      const newMap = new Map(prev);
      newMap.delete(`${hostId}:${instanceId}`);
      return newMap;
    });
  }, []);

  /**
   * C4: pull progress for one host's copy of a model.
   *
   * Keyed by host, not just source: two hosts pulling the same model produce
   * two independent progressions, and matching on the source alone showed
   * whichever arrived last — potentially a different host's download.
   *
   * `hostId` may be null when the caller does not know which host is pulling
   * yet (a shortfall CREATE has not landed a replica), in which case the
   * newest entry for the source is the best available answer.
   */
  const getPullProgress = useCallback(
    (hostId: string | null | undefined, sourceUri: string): PullProgressEvent | undefined => {
      if (!sourceUri) return undefined;
      if (hostId) return pullProgress.get(`${hostId}|${sourceUri}`);
      let latest: PullProgressEvent | undefined;
      for (const [key, entry] of pullProgress) {
        if (key.endsWith(`|${sourceUri}`)) {
          if (!latest || (entry.timestamp ?? '') > (latest.timestamp ?? '')) {
            latest = entry;
          }
        }
      }
      return latest;
    },
    [pullProgress],
  );

  return {
    isConnected,
    hosts,
    pendingHosts,
    hostInstances,
    requests,
    instanceStates,
    logs,
    gatewayRequests,
    gatewayFilter,
    intents,
    pullProgress,
    endpoints,
    apiKeys,
    aggregates,
    concurrency,
    instanceStateStaleMs,
    getInstanceLogs,
    getInstanceState,
    getPullProgress,
    clearInstanceLogs,
    removeRequest,
    setFilter,
    clearGatewayRequests,
    registerHandler,
    registerRoutingSnapshotHandler,
  };
}
