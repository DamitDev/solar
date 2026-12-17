import { useEffect, useMemo, useState, useCallback, useRef } from 'react';
import { Activity, CheckCircle2, RefreshCw } from 'lucide-react';
import solarClient from '@/api/client';
import { ApiEndpoint, GatewayStats, GatewayRequestSummary } from '@/api/types';
import { useEventStreamContext } from '@/context/EventStreamContext';
import { useFallbackPolling } from '@/hooks/useFallbackPolling';
import { mergeRealtimeStats } from '@/lib/gatewayStats';
import { formatHitRatio, formatTokenCount } from '@/lib/utils';
import { Sparkline } from './charts/Sparkline';
import { NORD, seriesColor } from './charts/chartTheme';
import { useGatewayTimeseries } from '@/hooks/useGatewayTimeseries';
import { BreakdownRow, BreakdownTable } from './gateway/BreakdownTable';
import { EventsPanel } from './gateway/EventsPanel';
import { TrafficChart } from './gateway/TrafficChart';

function isoInput(dt: Date) {
  const pad = (n: number) => String(n).padStart(2, '0');
  const yyyy = dt.getFullYear();
  const mm = pad(dt.getMonth() + 1);
  const dd = pad(dt.getDate());
  const hh = pad(dt.getHours());
  const mi = pad(dt.getMinutes());
  return `${yyyy}-${mm}-${dd}T${hh}:${mi}`;
}

// Format date as YYYY-MM-DD HH:MM:SS (24-hour)
function formatDateTime(dateStr: string): string {
  const d = new Date(dateStr);
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

type TimePreset = '1h' | '12h' | '1d' | '7d' | '1m' | '1y' | 'custom';

function calculatePresetDates(preset: TimePreset): { from: string; to: string } {
  const now = new Date();
  const to = isoInput(now);
  let fromDate: Date;

  switch (preset) {
    case '1h':
      fromDate = new Date(now.getTime() - 60 * 60 * 1000);
      break;
    case '12h':
      fromDate = new Date(now.getTime() - 12 * 60 * 60 * 1000);
      break;
    case '1d':
      fromDate = new Date(now.getTime() - 24 * 60 * 60 * 1000);
      break;
    case '7d':
      fromDate = new Date(now.getTime() - 7 * 24 * 60 * 60 * 1000);
      break;
    case '1m':
      fromDate = new Date(now.getTime() - 30 * 24 * 60 * 60 * 1000);
      break;
    case '1y':
      fromDate = new Date(now.getTime() - 365 * 24 * 60 * 60 * 1000);
      break;
    case 'custom':
    default:
      const nowUtc = new Date();
      const startOfToday = new Date(
        Date.UTC(nowUtc.getUTCFullYear(), nowUtc.getUTCMonth(), nowUtc.getUTCDate(), 0, 0, 0),
      );
      return { from: isoInput(startOfToday), to };
  }

  return { from: isoInput(fromDate), to };
}

export function GatewayDashboard() {
  const { gatewayRequests, setFilter, clearGatewayRequests, isConnected } = useEventStreamContext();
  const countedIdsRef = useRef<Set<string>>(new Set());
  const gatewayRequestsRef = useRef(gatewayRequests);
  gatewayRequestsRef.current = gatewayRequests;

  // Time range - initialize with 1d preset
  const initialPreset: TimePreset = '1d';
  const initialDates = calculatePresetDates(initialPreset);
  const [preset, setPreset] = useState<TimePreset>(initialPreset);
  const [from, setFrom] = useState<string>(initialDates.from);
  const [to, setTo] = useState<string>(initialDates.to);

  // Stats (always fetched via REST for aggregates)
  const [stats, setStats] = useState<GatewayStats | null>(null);
  const [loadingStats, setLoadingStats] = useState(false);

  // Filters
  const [statusFilter, setStatusFilter] = useState<'all' | 'success' | 'error' | 'missed'>('all');
  const [requestTypeFilter, setRequestTypeFilter] = useState<string>('all');
  const [hostFilter, setHostFilter] = useState<string>('all');
  const [modelFilter, setModelFilter] = useState<string>('all');
  const [endpointFilter, setEndpointFilter] = useState<string>('all');

  // Endpoints list (for filter dropdown and per-endpoint cards)
  const [endpoints, setEndpoints] = useState<ApiEndpoint[]>([]);
  const [endpointStats, setEndpointStats] = useState<Record<string, GatewayStats>>({});

  // Historical requests (REST fallback when not live or for pagination)
  const [historicalRequests, setHistoricalRequests] = useState<GatewayRequestSummary[]>([]);
  const [loadingReqs, setLoadingReqs] = useState(false);
  const [page, setPage] = useState(1);
  const [limit, setLimit] = useState(15);
  const [totalRequests, setTotalRequests] = useState(0);
  const [live, setLive] = useState(true);

  const fromIso = useMemo(() => new Date(from).toISOString(), [from]);
  const toIso = useMemo(() => new Date(to).toISOString(), [to]);

  // Available hosts and models from stats
  const availableHosts = useMemo(
    () => stats?.hosts?.map((h) => ({ id: h.host_id, name: h.host_name || h.host_id })) || [],
    [stats],
  );
  const availableModels = useMemo(() => stats?.models?.map((m) => m.model) || [], [stats]);
  const endpointNameById = useMemo(() => new Map(endpoints.map((ep) => [ep.id, ep.name])), [endpoints]);
  const hostNameById = useMemo(
    () => new Map((stats?.hosts ?? []).map((h) => [h.host_id, h.host_name || h.host_id])),
    [stats],
  );

  const hostNameFor = useCallback((hostId: string) => hostNameById.get(hostId), [hostNameById]);

  // The chart gets raw grouping keys back (endpoint ids, host ids); only the
  // page knows how to name them.
  const chartLabelFor = useCallback(
    (split: string, key: string) => {
      if (split === 'endpoint') return endpointNameById.get(key) ?? 'Unknown endpoint';
      if (split === 'host') return hostNameById.get(key) ?? key.slice(0, 8);
      return key;
    },
    [endpointNameById, hostNameById],
  );

  // Sparklines always show the whole range, unfiltered by the selected card --
  // otherwise picking one endpoint would flatten every other card's trend.
  const { data: endpointTrends } = useGatewayTimeseries({
    from: fromIso,
    to: toIso,
    groupBy: 'endpoint',
    endpointId: null,
    requestType: requestTypeFilter,
  });

  // Keyed off the series order so a card's spark is the same color as that
  // endpoint's band in the traffic chart.
  const sparklineByEndpoint = useMemo(() => {
    const map = new Map<string, { values: number[]; color: string }>();
    (endpointTrends?.series ?? []).forEach((series, i) => {
      map.set(series.key, {
        values: series.points.map((p) => p.success + p.error + p.missed),
        color: seriesColor(i),
      });
    });
    return map;
  }, [endpointTrends]);

  const modelRows = useMemo<BreakdownRow[]>(
    () => (stats?.models ?? []).map((m) => ({ id: m.model, label: m.model, ...m })),
    [stats],
  );

  const hostRows = useMemo<BreakdownRow[]>(
    () => (stats?.hosts ?? []).map((h) => ({ id: h.host_id, label: h.host_name || h.host_id, ...h })),
    [stats],
  );

  const userRows = useMemo<BreakdownRow[]>(
    () =>
      (stats?.users ?? []).map((u) => ({
        id: u.api_key_id,
        label: u.api_key_name,
        endpoint_label: u.endpoint_name ?? undefined,
        completed: u.completed,
        token_in: u.token_in,
        token_in_measured: u.token_in_measured,
        token_cached: u.token_cached,
        token_out: u.token_out,
        avg_duration_s: u.avg_duration_s,
      })),
    [stats],
  );

  const allEndpointsSparkline = useMemo(
    () => (endpointTrends?.points ?? []).map((p) => p.success + p.error + p.missed),
    [endpointTrends],
  );

  // Update dates when preset changes
  useEffect(() => {
    if (preset !== 'custom') {
      const { from: newFrom, to: newTo } = calculatePresetDates(preset);
      setFrom(newFrom);
      setTo(newTo);
    }
  }, [preset]);

  // Update WebSocket filter when local filter changes
  useEffect(() => {
    setFilter({
      status: statusFilter,
      request_type: requestTypeFilter,
      host_id: hostFilter !== 'all' ? hostFilter : null,
      model: modelFilter !== 'all' ? modelFilter : null,
      endpoint_id: endpointFilter !== 'all' ? endpointFilter : null,
    });
    clearGatewayRequests();
  }, [statusFilter, requestTypeFilter, hostFilter, modelFilter, endpointFilter, setFilter, clearGatewayRequests]);

  // Fetch endpoints on mount — C5: event-driven via endpoints_update,
  // REST as fallback while the event stream has no records yet.
  const { endpoints: eventEndpoints, isConnected: streamConnected } = useEventStreamContext();
  useEffect(() => {
    if (eventEndpoints.length > 0) {
      setEndpoints(eventEndpoints);
      return;
    }
    solarClient
      .getEndpoints()
      .then(setEndpoints)
      .catch(() => setEndpoints([]));
  }, [eventEndpoints]);

  useFallbackPolling(
    () => {
      solarClient
        .getEndpoints()
        .then(setEndpoints)
        .catch(() => setEndpoints([]));
    },
    { enabled: !streamConnected, intervalMs: 15000 },
  );

  // Fetch data functions
  const fetchStats = useCallback(async () => {
    setLoadingStats(true);
    try {
      const s = await solarClient.getGatewayStats({
        from: fromIso,
        to: toIso,
        request_type: requestTypeFilter !== 'all' ? requestTypeFilter : undefined,
        endpoint_id: endpointFilter !== 'all' ? endpointFilter : undefined,
      });
      setStats(s);
      countedIdsRef.current = new Set(gatewayRequestsRef.current.map((r) => r.request_id));
    } catch (err) {
      console.error('Failed to fetch gateway stats:', err);
    } finally {
      setLoadingStats(false);
    }
  }, [fromIso, toIso, requestTypeFilter, endpointFilter]);

  const fetchEndpointStats = useCallback(async () => {
    try {
      const baseParams = {
        from: fromIso,
        to: toIso,
        request_type: requestTypeFilter !== 'all' ? requestTypeFilter : undefined,
      };
      const results: Record<string, GatewayStats> = {};
      const allStats = await solarClient.getGatewayStats(baseParams);
      results['all'] = allStats;
      await Promise.all(
        endpoints.map(async (ep) => {
          try {
            const s = await solarClient.getGatewayStats({ ...baseParams, endpoint_id: ep.id });
            results[ep.id] = s;
          } catch {
            /* individual endpoint stat failure is non-fatal */
          }
        }),
      );
      setEndpointStats(results);
    } catch (err) {
      console.error('Failed to fetch endpoint stats:', err);
    }
  }, [fromIso, toIso, requestTypeFilter, endpoints]);

  const fetchRequests = useCallback(async () => {
    setLoadingReqs(true);
    try {
      const res = await solarClient.listGatewayRequests({
        from: fromIso,
        to: toIso,
        status: statusFilter !== 'all' ? statusFilter : undefined,
        request_type: requestTypeFilter !== 'all' ? requestTypeFilter : undefined,
        host_id: hostFilter !== 'all' ? hostFilter : undefined,
        model: modelFilter !== 'all' ? modelFilter : undefined,
        endpoint_id: endpointFilter !== 'all' ? endpointFilter : undefined,
        page,
        limit,
      });
      setHistoricalRequests(res.items);
      setTotalRequests(res.total);
    } catch (err) {
      console.error('Failed to fetch gateway requests:', err);
    } finally {
      setLoadingReqs(false);
    }
  }, [fromIso, toIso, statusFilter, requestTypeFilter, hostFilter, modelFilter, endpointFilter, page, limit]);

  const refreshAll = useCallback(() => {
    fetchStats();
    fetchRequests();
    fetchEndpointStats();
  }, [fetchStats, fetchRequests, fetchEndpointStats]);

  // Load data when filters, time range, or pagination change
  useEffect(() => {
    fetchStats();
    fetchRequests();
  }, [fetchStats, fetchRequests]);

  // Fetch per-endpoint stats when endpoints or time range change
  useEffect(() => {
    fetchEndpointStats();
  }, [fetchEndpointStats]);

  // Periodic refresh when live -- only poll when Socket.IO is not connected
  useEffect(() => {
    if (!live) return;
    const interval = isConnected ? 120000 : 30000;
    const id = window.setInterval(() => {
      if (preset !== 'custom') {
        const { from: newFrom, to: newTo } = calculatePresetDates(preset);
        setFrom(newFrom);
        setTo(newTo);
      }
    }, interval);
    return () => window.clearInterval(id);
  }, [live, preset, isConnected]);

  // Realtime stats update from Socket.IO gateway_request events
  useEffect(() => {
    if (!stats || !live) return;

    const seen = countedIdsRef.current;
    const newItems = gatewayRequests.filter((r) => !seen.has(r.request_id));
    if (newItems.length === 0) return;

    for (const r of newItems) seen.add(r.request_id);

    setStats((prev) => (prev ? mergeRealtimeStats(prev, newItems) : prev));
  }, [gatewayRequests, live, stats]);

  // Combine requests for display
  const displayRequests = useMemo(() => {
    if (!live || page > 1) {
      return historicalRequests.slice(0, limit);
    } else {
      let wsFiltered = gatewayRequests;
      if (statusFilter !== 'all') {
        wsFiltered = wsFiltered.filter((r) => r.status === statusFilter);
      }
      if (requestTypeFilter !== 'all') {
        wsFiltered = wsFiltered.filter((r) => r.request_type === requestTypeFilter);
      }
      if (hostFilter !== 'all') {
        wsFiltered = wsFiltered.filter((r) => r.host_id === hostFilter);
      }
      if (modelFilter !== 'all') {
        wsFiltered = wsFiltered.filter((r) => (r.resolved_model || r.model) === modelFilter);
      }
      const wsIds = new Set(wsFiltered.map((r) => r.request_id));
      const filteredHistorical = historicalRequests.filter((r) => !wsIds.has(r.request_id));
      const merged = [...wsFiltered, ...filteredHistorical];
      return merged.slice(0, limit);
    }
  }, [
    live,
    page,
    gatewayRequests,
    historicalRequests,
    limit,
    statusFilter,
    requestTypeFilter,
    hostFilter,
    modelFilter,
  ]);

  return (
    <div className="max-w-7xl mx-auto p-6 space-y-8">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <Activity className="text-nord-8" />
          <h1 className="text-2xl font-semibold text-nord-6">Gateway Monitoring</h1>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => setLive((v) => !v)}
            className={`px-3 py-2 rounded ${live ? 'bg-nord-10 text-nord-6' : 'bg-nord-3 text-nord-6 hover:bg-nord-2'}`}
            title={live ? 'Auto-refresh enabled' : 'Enable auto-refresh'}
          >
            {live ? 'Auto' : 'Manual'}
          </button>
          <div className="flex items-center gap-1">
            {(['1h', '12h', '1d', '7d', '1m', '1y', 'custom'] as TimePreset[]).map((p) => (
              <button
                key={p}
                onClick={() => setPreset(p)}
                className={`px-3 py-1 text-sm rounded ${
                  preset === p ? 'bg-nord-10 text-nord-6 font-medium' : 'bg-nord-2 text-nord-6 hover:bg-nord-3'
                }`}
              >
                {p === 'custom' ? 'Custom' : p}
              </button>
            ))}
          </div>
          {preset === 'custom' && (
            <>
              <input
                type="datetime-local"
                value={from}
                onChange={(e) => {
                  setFrom(e.target.value);
                  setPreset('custom');
                }}
                className="bg-nord-1 text-nord-6 border border-nord-3 rounded px-2 py-1"
              />
              <span className="text-nord-4">to</span>
              <input
                type="datetime-local"
                value={to}
                onChange={(e) => {
                  setTo(e.target.value);
                  setPreset('custom');
                }}
                className="bg-nord-1 text-nord-6 border border-nord-3 rounded px-2 py-1"
              />
            </>
          )}
          <select
            value={endpointFilter}
            onChange={(e) => {
              setPage(1);
              setEndpointFilter(e.target.value);
            }}
            className="bg-nord-2 text-nord-6 border border-nord-3 rounded px-2 py-1"
            title="Filter by endpoint"
          >
            <option value="all">All Endpoints</option>
            {endpoints.map((ep) => (
              <option key={ep.id} value={ep.id}>
                {ep.name}
              </option>
            ))}
          </select>
          <button onClick={refreshAll} className="px-3 py-2 bg-nord-3 text-nord-6 rounded hover:bg-nord-2">
            <RefreshCw size={16} className={loadingStats || loadingReqs ? 'animate-spin' : ''} />
          </button>
        </div>
      </div>

      {/* Stats cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7 gap-4">
        <div className="bg-nord-1 border border-nord-3 rounded p-4">
          <div className="text-nord-4 text-sm">Completed</div>
          <div className="text-nord-14 text-2xl font-semibold">{stats?.completed ?? '—'}</div>
        </div>
        <div className="bg-nord-1 border border-nord-3 rounded p-4">
          <div className="text-nord-4 text-sm">Missed</div>
          <div className="text-nord-11 text-2xl font-semibold">{stats?.missed ?? '—'}</div>
        </div>
        <div className="bg-nord-1 border border-nord-3 rounded p-4">
          <div className="text-nord-4 text-sm">Errors</div>
          <div className="text-nord-12 text-2xl font-semibold">{stats?.error ?? '—'}</div>
        </div>
        <div className="bg-nord-1 border border-nord-3 rounded p-4">
          <div className="text-nord-4 text-sm">Rerouted Requests</div>
          <div className="text-nord-13 text-2xl font-semibold">{stats?.rerouted_requests ?? '—'}</div>
        </div>
        <div className="bg-nord-1 border border-nord-3 rounded p-4">
          <div className="text-nord-4 text-sm">Input tokens</div>
          <div className="text-nord-6 text-lg">{formatTokenCount(stats?.token_in_total)}</div>
          <div className="text-nord-4 text-xs">
            miss {formatTokenCount((stats?.token_in_total ?? 0) - (stats?.token_cached_total ?? 0))} • hit{' '}
            {formatTokenCount(stats?.token_cached_total)}
          </div>
          <div className="text-nord-4 text-xs">avg {formatTokenCount(stats?.avg_tokens_in)}</div>
        </div>
        <div className="bg-nord-1 border border-nord-3 rounded p-4">
          <div className="text-nord-4 text-sm">Cache hit</div>
          <div className="text-nord-13 text-2xl font-semibold">
            {stats?.cache_hit_rate != null ? `${(stats.cache_hit_rate * 100).toFixed(1)}%` : '—'}
          </div>
          <div className="text-nord-4 text-xs">of measured input</div>
        </div>
        <div className="bg-nord-1 border border-nord-3 rounded p-4">
          <div className="text-nord-4 text-sm">Output tokens</div>
          <div className="text-nord-6 text-lg">{formatTokenCount(stats?.token_out_total)}</div>
          <div className="text-nord-4 text-xs">avg {formatTokenCount(stats?.avg_tokens_out)}</div>
        </div>
      </div>

      <TrafficChart
        from={fromIso}
        to={toIso}
        endpointId={endpointFilter !== 'all' ? endpointFilter : null}
        requestType={requestTypeFilter}
        labelFor={chartLabelFor}
      />

      {/* Per-endpoint usage cards */}
      {endpoints.length > 0 && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-6 gap-3">
          <div
            className={`border rounded p-3 text-sm cursor-pointer transition-colors ${
              endpointFilter === 'all' ? 'bg-nord-10/20 border-nord-10' : 'bg-nord-1 border-nord-3 hover:border-nord-4'
            }`}
            onClick={() => {
              setPage(1);
              setEndpointFilter('all');
            }}
            title="Show all endpoints"
          >
            <div className="text-nord-6 font-medium">All</div>
            <div className="text-nord-4 text-xs mt-1">
              {(() => {
                const all = endpointStats['all'];
                const totalReqs = all ? all.completed + all.missed + all.error : 0;
                const totalTokens = all ? all.token_in_total + all.token_out_total : 0;
                return `${totalReqs} reqs • ${formatTokenCount(totalTokens)} tokens`;
              })()}
            </div>
            <div className="mt-2">
              {/* Neutral, so the total is not mistaken for one of the endpoint colors. */}
              <Sparkline values={allEndpointsSparkline} color={NORD.text} />
            </div>
          </div>
          {endpoints.map((ep) => {
            const epStats = endpointStats[ep.id];
            const totalReqs = (epStats?.completed ?? 0) + (epStats?.missed ?? 0) + (epStats?.error ?? 0);
            const totalTokens = (epStats?.token_in_total ?? 0) + (epStats?.token_out_total ?? 0);
            const avgLatency = epStats?.models?.length
              ? epStats.models.reduce((sum, m) => sum + m.avg_duration_s * m.completed, 0) / (epStats.completed || 1)
              : null;
            const isSelected = endpointFilter === ep.id;
            return (
              <div
                key={ep.id}
                className={`border rounded p-3 text-sm cursor-pointer transition-colors ${
                  isSelected ? 'bg-nord-10/20 border-nord-10' : 'bg-nord-1 border-nord-3 hover:border-nord-4'
                }`}
                onClick={() => {
                  setPage(1);
                  setEndpointFilter(ep.id);
                }}
                title={`Filter to ${ep.name}`}
              >
                <div className="text-nord-6 font-medium truncate">{ep.name}</div>
                <div className="text-nord-4 text-xs mt-1">
                  {totalReqs} reqs • {formatTokenCount(totalTokens)} tokens
                  {avgLatency != null && ` • ${avgLatency.toFixed(2)}s avg`}
                </div>
                <div className="mt-2">
                  <Sparkline
                    values={sparklineByEndpoint.get(ep.id)?.values ?? []}
                    color={sparklineByEndpoint.get(ep.id)?.color}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}

      <EventsPanel
        from={fromIso}
        to={toIso}
        endpointId={endpointFilter !== 'all' ? endpointFilter : null}
        live={live}
        hostNameFor={hostNameFor}
      />

      {/* Requests table */}
      <div className="bg-nord-1 border border-nord-3 rounded">
        <div className="p-4 flex items-center justify-between border-b border-nord-3">
          <div className="text-nord-6 font-medium">Requests</div>
          <div className="flex items-center gap-2 flex-wrap">
            <select
              value={statusFilter}
              onChange={(e) => {
                setPage(1);
                setStatusFilter(e.target.value as any);
              }}
              className="bg-nord-2 text-nord-6 border border-nord-3 rounded px-2 py-1"
            >
              <option value="all">All Status</option>
              <option value="success">Success</option>
              <option value="error">Error</option>
              <option value="missed">Missed</option>
            </select>
            <select
              value={requestTypeFilter}
              onChange={(e) => {
                setPage(1);
                setRequestTypeFilter(e.target.value);
              }}
              className="bg-nord-2 text-nord-6 border border-nord-3 rounded px-2 py-1"
            >
              <option value="all">All Types</option>
              <option value="chat">Chat</option>
              <option value="completion">Completion</option>
              <option value="embedding">Embedding</option>
              <option value="classification">Classification</option>
              <option value="transcription">Transcription</option>
              <option value="decision">Decision</option>
              <option value="rerank">Rerank</option>
            </select>
            <select
              value={hostFilter}
              onChange={(e) => {
                setPage(1);
                setHostFilter(e.target.value);
              }}
              className="bg-nord-2 text-nord-6 border border-nord-3 rounded px-2 py-1"
            >
              <option value="all">All Hosts</option>
              {availableHosts.map((h) => (
                <option key={h.id} value={h.id}>
                  {h.name}
                </option>
              ))}
            </select>
            <select
              value={modelFilter}
              onChange={(e) => {
                setPage(1);
                setModelFilter(e.target.value);
              }}
              className="bg-nord-2 text-nord-6 border border-nord-3 rounded px-2 py-1"
            >
              <option value="all">All Models</option>
              {availableModels.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
            <button onClick={fetchRequests} className="px-3 py-2 bg-nord-3 text-nord-6 rounded hover:bg-nord-2">
              <RefreshCw size={16} className={loadingReqs ? 'animate-spin' : ''} />
            </button>
          </div>
        </div>
        <div className="overflow-auto">
          {/* table-fixed: columns get proportional widths, so the table is
              always exactly container-width and long text truncates instead
              of stretching the table into a horizontal scroll. */}
          <table className="w-full table-fixed text-sm">
            <thead className="bg-nord-2 text-nord-4">
              <tr>
                <th className="w-[13%] text-left px-3 py-2">Time</th>
                <th className="text-left px-3 py-2">Endpoint</th>
                <th className="text-left px-3 py-2">User</th>
                <th className="text-left px-3 py-2">Type</th>
                <th className="text-left px-3 py-2">Model</th>
                <th className="text-left px-3 py-2">Status</th>
                <th className="text-left px-3 py-2">Host</th>
                <th className="w-[5%] text-left px-3 py-2">Miss</th>
                <th className="w-[5%] text-left px-3 py-2">Hit</th>
                <th className="w-[6%] text-left px-3 py-2">Output</th>
                <th className="w-[7%] text-left px-3 py-2 whitespace-nowrap overflow-hidden">Hit ratio</th>
                <th className="w-[7%] text-left px-3 py-2 whitespace-nowrap overflow-hidden">Duration</th>
                <th className="w-[6%] text-left px-3 py-2 whitespace-nowrap overflow-hidden">Attempts</th>
              </tr>
            </thead>
            <tbody className="text-nord-6">
              {displayRequests.length ? (
                displayRequests.map((r: GatewayRequestSummary) => (
                  <tr key={r.request_id} className="border-t border-nord-3">
                    <td className="px-3 py-2">
                      <span
                        className="inline-block max-w-full overflow-hidden text-ellipsis whitespace-nowrap align-middle"
                        title={formatDateTime(r.end_timestamp)}
                      >
                        {formatDateTime(r.end_timestamp)}
                      </span>
                    </td>
                    <td className="px-3 py-2">
                      <span
                        className="text-xs px-2 py-0.5 rounded bg-nord-2 text-nord-4 inline-block max-w-full overflow-hidden text-ellipsis whitespace-nowrap align-middle"
                        title={r.endpoint_id ? (endpointNameById.get(r.endpoint_id) ?? r.endpoint_id) : undefined}
                      >
                        {r.endpoint_id ? (endpointNameById.get(r.endpoint_id) ?? r.endpoint_id) : '—'}
                      </span>
                    </td>
                    <td className="px-3 py-2">
                      <span
                        className="inline-block max-w-full overflow-hidden text-ellipsis whitespace-nowrap align-middle text-nord-4"
                        title={r.api_key_name ?? undefined}
                      >
                        {r.api_key_name || '—'}
                      </span>
                    </td>
                    <td className="px-3 py-2">
                      <span className="text-xs px-2 py-0.5 rounded bg-nord-2 text-nord-4">
                        {r.request_type || 'unknown'}
                      </span>
                    </td>
                    <td className="px-3 py-2">
                      <span
                        className="inline-block max-w-full overflow-hidden text-ellipsis whitespace-nowrap align-middle"
                        title={r.resolved_model || r.model}
                      >
                        {r.resolved_model || r.model}
                      </span>
                    </td>
                    <td className="px-3 py-2">
                      {r.status === 'success' ? (
                        <span className="text-nord-14 flex items-center gap-1">
                          <CheckCircle2 size={14} /> success
                        </span>
                      ) : r.status === 'missed' ? (
                        <span className="text-nord-11">missed</span>
                      ) : (
                        <span className="text-nord-12">error</span>
                      )}
                    </td>
                    <td className="px-3 py-2">
                      <span
                        className="inline-block max-w-full overflow-hidden text-ellipsis whitespace-nowrap align-middle text-nord-4"
                        title={r.host_name || r.host_id}
                      >
                        {r.host_name || r.host_id || '—'}
                      </span>
                    </td>
                    <td
                      className="px-3 py-2"
                      title={
                        r.cached_tokens == null && r.prompt_tokens != null
                          ? `${formatTokenCount(r.prompt_tokens)} prompt tokens (cache split not attributed)`
                          : undefined
                      }
                    >
                      {r.cached_tokens != null && r.prompt_tokens != null
                        ? formatTokenCount(r.prompt_tokens - r.cached_tokens)
                        : '—'}
                    </td>
                    <td className="px-3 py-2">{r.cached_tokens != null ? formatTokenCount(r.cached_tokens) : '—'}</td>
                    <td className="px-3 py-2">{formatTokenCount(r.completion_tokens)}</td>
                    <td className="px-3 py-2">{formatHitRatio(r.cached_tokens, r.prompt_tokens)}</td>
                    <td className="px-3 py-2">{r.duration_s?.toFixed(2)}s</td>
                    <td className="px-3 py-2">{r.attempts}</td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={13} className="px-3 py-6 text-center text-nord-4">
                    No data
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
        <div className="p-3 border-t border-nord-3 flex items-center justify-between text-sm text-nord-4">
          <div>
            Page {page} • {totalRequests} total
          </div>
          <div className="flex items-center gap-2">
            <button
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="px-3 py-1 bg-nord-2 text-nord-6 rounded disabled:opacity-50"
            >
              Prev
            </button>
            <button
              disabled={displayRequests.length < limit}
              onClick={() => setPage((p) => p + 1)}
              className="px-3 py-1 bg-nord-2 text-nord-6 rounded disabled:opacity-50"
            >
              Next
            </button>
            <select
              value={limit}
              onChange={(e) => {
                setPage(1);
                setLimit(parseInt(e.target.value, 10));
              }}
              className="bg-nord-2 text-nord-6 border border-nord-3 rounded px-2 py-1"
            >
              <option value={15}>15</option>
              <option value={25}>25</option>
              <option value={50}>50</option>
              <option value={100}>100</option>
            </select>
          </div>
        </div>
      </div>

      {/* Breakdown tables: By User is wider (Endpoint + Tokens columns), so it
          sits full-width below the two compact summaries. */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <BreakdownTable title="By Model" labelHeading="Model" rows={modelRows} compact />
        <BreakdownTable title="By Host" labelHeading="Host" rows={hostRows} compact />
      </div>
      <BreakdownTable
        title="By User"
        labelHeading="User"
        rows={userRows}
        showEndpoint
        showHitRatio
        showTokens
        defaultSort={{ key: 'tokens', direction: 'desc' }}
      />
    </div>
  );
}
