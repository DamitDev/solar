import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertCircle, Gauge, Pencil, Plus, RefreshCw, Trash2 } from 'lucide-react';
import solarClient from '@/api/client';
import type { ConcurrencyGroup, ConcurrencyIdeal, ConcurrencyLoadEntry, ConcurrencyLoadResponse } from '@/api/types';
import { extractApiError } from '@/lib/apiErrors';
import { DeleteConcurrencyGroupModal } from './DeleteConcurrencyGroupModal';
import { GroupFormModal } from './GroupFormModal';

const LOAD_POLL_INTERVAL_MS = 3000;

function errorMessage(err: unknown, fallback: string): string {
  return extractApiError(err).message || fallback;
}

function normalizeLoadResponse(value: ConcurrencyLoadResponse | null | undefined): ConcurrencyLoadResponse | null {
  if (!value || typeof value !== 'object') return null;
  return {
    ...value,
    models: Array.isArray(value.models) ? value.models : [],
  };
}

function IdealRow({
  model,
  busy,
  onSave,
  onRemove,
}: {
  model: ConcurrencyLoadEntry;
  busy: boolean;
  onSave: (alias: string, ideal: number) => Promise<void>;
  onRemove: (alias: string) => Promise<void>;
}) {
  const [value, setValue] = useState(model.ideal === null ? '' : String(model.ideal));
  const [rowError, setRowError] = useState<string | null>(null);

  useEffect(() => {
    setValue(model.ideal === null ? '' : String(model.ideal));
  }, [model.ideal]);

  const handleSave = async () => {
    const raw = value.trim();
    const ideal = Number(raw);
    if (!/^\d+$/.test(raw) || !Number.isSafeInteger(ideal) || ideal <= 0) {
      setRowError('Enter a positive whole number.');
      return;
    }
    setRowError(null);
    await onSave(model.alias, ideal);
  };

  const handleRemove = async () => {
    setRowError(null);
    await onRemove(model.alias);
  };

  return (
    <tr className="border-b border-nord-3 last:border-b-0 hover:bg-nord-2 transition-colors">
      <td className="py-2.5 pl-4 pr-4 font-mono text-nord-6">{model.alias}</td>
      <td className="py-2.5 pr-4">
        <input
          type="number"
          value={value}
          onChange={(e) => setValue(e.target.value)}
          disabled={busy}
          placeholder="Unlimited"
          aria-label={`Ideal for ${model.alias}`}
          className="w-24 px-2 py-1.5 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:outline-none focus:ring-2 focus:ring-nord-10 disabled:opacity-60"
        />
        {rowError && <p className="text-xs text-nord-11 mt-1">{rowError}</p>}
      </td>
      <td className="py-2.5 pr-4 text-right whitespace-nowrap">
        <button
          type="button"
          onClick={() => void handleSave()}
          disabled={busy}
          aria-label={`Save ideal for ${model.alias}`}
          className="px-2.5 py-1.5 rounded-md bg-nord-3 text-nord-4 hover:text-nord-6 transition-colors text-xs disabled:opacity-50"
        >
          Save
        </button>
        <button
          type="button"
          onClick={() => void handleRemove()}
          disabled={busy || model.ideal === null}
          aria-label={`Remove ideal for ${model.alias}`}
          title={model.ideal === null ? 'No ideal configured' : 'Remove ideal'}
          className="ml-2 px-2.5 py-1.5 rounded-md bg-nord-3 text-nord-4 hover:text-nord-11 transition-colors text-xs disabled:opacity-50"
        >
          Remove
        </button>
      </td>
    </tr>
  );
}

export function ConcurrencyPage() {
  const [groups, setGroups] = useState<ConcurrencyGroup[]>([]);
  const [ideals, setIdeals] = useState<ConcurrencyIdeal[]>([]);
  const [load, setLoad] = useState<ConcurrencyLoadResponse | null>(null);
  const [initialLoading, setInitialLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [pollError, setPollError] = useState<string | null>(null);
  const [busyIdeals, setBusyIdeals] = useState<Set<string>>(() => new Set());
  const [groupFormTarget, setGroupFormTarget] = useState<ConcurrencyGroup | 'new' | null>(null);
  const [deleteGroupTarget, setDeleteGroupTarget] = useState<ConcurrencyGroup | null>(null);
  const mountedRef = useRef(true);
  const requestSeqRef = useRef(0);
  const fetchAllSeqRef = useRef(0);
  const activeLoadRequestsRef = useRef(0);

  const fetchAll = useCallback(async () => {
    if (!mountedRef.current) return;
    const requestId = ++requestSeqRef.current;
    fetchAllSeqRef.current = requestId;
    activeLoadRequestsRef.current += 1;
    setRefreshing(true);
    try {
      const [nextGroups, nextIdeals, nextLoad] = await Promise.all([
        solarClient.getConcurrencyGroups(),
        solarClient.getConcurrencyIdeals(),
        solarClient.getConcurrencyLoad(),
      ]);
      if (!mountedRef.current || requestId !== requestSeqRef.current) return;
      setGroups(Array.isArray(nextGroups) ? nextGroups : []);
      setIdeals(Array.isArray(nextIdeals) ? nextIdeals : []);
      setLoad(normalizeLoadResponse(nextLoad));
      setError(null);
      setPollError(null);
    } catch (err) {
      if (mountedRef.current && requestId === requestSeqRef.current) {
        setError(errorMessage(err, 'Failed to load concurrency data'));
      }
    } finally {
      activeLoadRequestsRef.current = Math.max(0, activeLoadRequestsRef.current - 1);
      if (mountedRef.current && fetchAllSeqRef.current === requestId) {
        setInitialLoading(false);
        setRefreshing(false);
      }
    }
  }, []);

  const fetchLoad = useCallback(async () => {
    if (!mountedRef.current) return;
    const requestId = ++requestSeqRef.current;
    activeLoadRequestsRef.current += 1;
    try {
      const nextLoad = await solarClient.getConcurrencyLoad();
      if (!mountedRef.current || requestId !== requestSeqRef.current) return;
      setLoad(normalizeLoadResponse(nextLoad));
      setPollError(null);
    } catch (err) {
      if (mountedRef.current && requestId === requestSeqRef.current) {
        setPollError(errorMessage(err, 'Failed to refresh concurrency load'));
      }
    } finally {
      activeLoadRequestsRef.current = Math.max(0, activeLoadRequestsRef.current - 1);
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    void fetchAll();
    const timer = window.setInterval(() => {
      if (!document.hidden && activeLoadRequestsRef.current === 0) void fetchLoad();
    }, LOAD_POLL_INTERVAL_MS);
    return () => {
      mountedRef.current = false;
      requestSeqRef.current += 1;
      fetchAllSeqRef.current += 1;
      window.clearInterval(timer);
    };
  }, [fetchAll, fetchLoad]);

  const setIdealBusy = useCallback((alias: string, busy: boolean) => {
    setBusyIdeals((current) => {
      const next = new Set(current);
      if (busy) next.add(alias);
      else next.delete(alias);
      return next;
    });
  }, []);

  const models = useMemo(() => {
    const byAlias = new Map<string, ConcurrencyLoadEntry>();
    for (const entry of load?.models ?? []) {
      byAlias.set(entry.alias, entry);
    }
    for (const ideal of ideals) {
      if (!byAlias.has(ideal.alias)) {
        byAlias.set(ideal.alias, { alias: ideal.alias, active: 0, ideal: ideal.ideal });
      }
    }
    return Array.from(byAlias.values()).sort((a, b) => a.alias.localeCompare(b.alias));
  }, [load, ideals]);

  const modelAliases = useMemo(() => models.map((model) => model.alias), [models]);
  const sortedGroups = useMemo(() => [...groups].sort((a, b) => a.name.localeCompare(b.name)), [groups]);

  const handleSaveIdeal = useCallback(
    async (alias: string, ideal: number) => {
      setIdealBusy(alias, true);
      setError(null);
      setPollError(null);
      try {
        await solarClient.putConcurrencyIdeal(alias, ideal);
        await fetchAll();
      } catch (err) {
        if (mountedRef.current) setError(errorMessage(err, `Failed to save ideal for ${alias}`));
      } finally {
        if (mountedRef.current) setIdealBusy(alias, false);
      }
    },
    [fetchAll, setIdealBusy],
  );

  const handleRemoveIdeal = useCallback(
    async (alias: string) => {
      setIdealBusy(alias, true);
      setError(null);
      setPollError(null);
      try {
        await solarClient.deleteConcurrencyIdeal(alias);
        await fetchAll();
      } catch (err) {
        if (mountedRef.current) setError(errorMessage(err, `Failed to remove ideal for ${alias}`));
      } finally {
        if (mountedRef.current) setIdealBusy(alias, false);
      }
    },
    [fetchAll, setIdealBusy],
  );

  const displayError = error ?? pollError;
  const hasData = load !== null || groups.length > 0 || ideals.length > 0;

  return (
    <div className="bg-nord-0 min-h-screen">
      <header className="bg-nord-1 shadow-lg">
        <div className="max-w-7xl mx-auto px-4 py-6 sm:px-6 lg:px-8">
          <div className="flex items-center justify-between">
            <div>
              <h1 className="text-3xl font-bold text-nord-6">Concurrency</h1>
              <p className="text-sm text-nord-4 mt-1">Group limits, per-model ideals, and live request load</p>
            </div>
            <button
              type="button"
              onClick={() => void fetchAll()}
              disabled={refreshing}
              className="flex items-center gap-2 px-4 py-2 bg-nord-3 text-nord-6 rounded-lg hover:bg-nord-2 transition-colors disabled:opacity-50"
            >
              <RefreshCw size={18} className={refreshing ? 'animate-spin' : ''} />
              Refresh
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 py-8 sm:px-6 lg:px-8">
        {initialLoading ? (
          <div className="flex items-center justify-center" style={{ minHeight: 240 }}>
            <div className="text-center">
              <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-nord-9 mx-auto mb-4" />
              <p className="text-nord-4">Loading...</p>
            </div>
          </div>
        ) : (
          <>
            {displayError && (
              <div
                role="alert"
                className="mb-6 p-4 bg-nord-11 bg-opacity-20 border border-nord-11 rounded-lg flex items-start gap-3"
              >
                <AlertCircle className="text-nord-11 flex-shrink-0" size={20} />
                <div>
                  <h2 className="font-semibold text-nord-6">Concurrency data unavailable</h2>
                  <p className="text-sm text-nord-4">{displayError}</p>
                  <button
                    type="button"
                    onClick={() => void fetchAll()}
                    disabled={refreshing}
                    className="mt-2 text-sm text-nord-8 hover:text-nord-6 flex items-center gap-1 disabled:opacity-50"
                  >
                    <RefreshCw size={14} /> Retry
                  </button>
                </div>
              </div>
            )}

            {(!displayError || hasData) && (
              <div className="space-y-8">
                <section aria-labelledby="concurrency-load-heading">
                  <div className="mb-3">
                    <h2 id="concurrency-load-heading" className="text-xl font-semibold text-nord-6">
                      Live model load
                    </h2>
                    <p className="text-sm text-nord-4 mt-1">
                      Concurrent requests currently admitted per model. Refreshes automatically every 3 seconds.
                    </p>
                  </div>
                  {models.length === 0 ? (
                    <div className="rounded-lg border border-nord-3 bg-nord-1 p-6 text-center text-sm text-nord-4">
                      No models reported yet. Registered models, configured ideals, and active traffic appear here.
                    </div>
                  ) : (
                    <div className="overflow-x-auto rounded-lg border border-nord-3 bg-nord-1">
                      <table className="w-full text-sm">
                        <thead>
                          <tr className="border-b border-nord-3 text-left text-xs text-nord-4">
                            <th className="py-2 pl-4 pr-4 font-medium">Model</th>
                            <th className="py-2 pr-4 font-medium">Active</th>
                            <th className="py-2 pr-4 font-medium">Ideal</th>
                            <th className="py-2 pr-4 font-medium">Status</th>
                          </tr>
                        </thead>
                        <tbody>
                          {models.map((model) => (
                            <tr key={model.alias} className="border-b border-nord-3 last:border-b-0 hover:bg-nord-2">
                              <td className="py-2.5 pl-4 pr-4 font-mono text-nord-6">{model.alias}</td>
                              <td className="py-2.5 pr-4 text-nord-6">{model.active}</td>
                              <td className="py-2.5 pr-4 text-nord-4">
                                {model.ideal === null ? 'Unlimited' : model.ideal}
                              </td>
                              <td className="py-2.5 pr-4">
                                {model.ideal !== null && model.active >= model.ideal ? (
                                  <span className="inline-flex px-2 py-0.5 rounded text-xs font-medium bg-nord-13 bg-opacity-20 text-nord-13 border border-nord-13">
                                    At/above ideal
                                  </span>
                                ) : model.ideal === null ? (
                                  <span className="text-xs text-nord-4">No ideal</span>
                                ) : (
                                  <span className="text-xs text-nord-4">Below ideal</span>
                                )}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </section>

                <section aria-labelledby="concurrency-ideals-heading">
                  <div className="mb-3">
                    <h2 id="concurrency-ideals-heading" className="text-xl font-semibold text-nord-6">
                      Per-model ideals
                    </h2>
                    <p className="text-sm text-nord-4 mt-1">
                      Set the ideal concurrent load for each model. At or above the ideal, only keys with zero active
                      calls are admitted.
                    </p>
                  </div>
                  {models.length === 0 ? (
                    <div className="rounded-lg border border-nord-3 bg-nord-1 p-6 text-center text-sm text-nord-4">
                      No models available to configure.
                    </div>
                  ) : (
                    <div className="overflow-x-auto rounded-lg border border-nord-3 bg-nord-1">
                      <table className="w-full text-sm">
                        <thead>
                          <tr className="border-b border-nord-3 text-left text-xs text-nord-4">
                            <th className="py-2 pl-4 pr-4 font-medium">Model</th>
                            <th className="py-2 pr-4 font-medium">Ideal</th>
                            <th className="py-2 pr-4 text-right font-medium">Actions</th>
                          </tr>
                        </thead>
                        <tbody>
                          {models.map((model) => (
                            <IdealRow
                              key={model.alias}
                              model={model}
                              busy={busyIdeals.has(model.alias)}
                              onSave={handleSaveIdeal}
                              onRemove={handleRemoveIdeal}
                            />
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </section>

                <section aria-labelledby="concurrency-groups-heading">
                  <div className="flex items-center justify-between gap-3 mb-3">
                    <div>
                      <h2 id="concurrency-groups-heading" className="text-xl font-semibold text-nord-6">
                        Concurrency groups
                      </h2>
                      <p className="text-sm text-nord-4 mt-1">
                        Named per-model limits assigned to API keys. Key overrides take precedence over group limits.
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => setGroupFormTarget('new')}
                      className="flex items-center gap-2 px-4 py-2 bg-nord-10 text-nord-6 rounded-lg hover:bg-nord-9 transition-colors font-medium shrink-0"
                    >
                      <Plus size={16} /> New group
                    </button>
                  </div>
                  {sortedGroups.length === 0 ? (
                    <div className="rounded-lg border border-nord-3 bg-nord-1 p-8 text-center">
                      <Gauge size={40} className="mx-auto text-nord-3 mb-3" />
                      <p className="text-nord-6 font-medium">No concurrency groups yet</p>
                      <p className="text-sm text-nord-4 mt-1">
                        Create a group to cap concurrent requests for selected models.
                      </p>
                    </div>
                  ) : (
                    <div className="grid gap-3 md:grid-cols-2">
                      {sortedGroups.map((group) => (
                        <div key={group.id} className="bg-nord-1 border border-nord-3 rounded-lg p-4">
                          <div className="flex items-start justify-between gap-3">
                            <div className="min-w-0">
                              <h3 className="text-base font-semibold text-nord-6">{group.name}</h3>
                              <div className="mt-2 flex flex-wrap gap-1.5">
                                {Object.entries(group.limits).length === 0 ? (
                                  <span className="text-xs text-nord-4">No limits configured (unlimited)</span>
                                ) : (
                                  Object.entries(group.limits).map(([alias, limit]) => (
                                    <code
                                      key={alias}
                                      className="px-1.5 py-0.5 bg-nord-2 border border-nord-3 rounded text-xs text-nord-5 font-mono"
                                    >
                                      {alias}: {limit}
                                    </code>
                                  ))
                                )}
                              </div>
                            </div>
                            <div className="flex items-center gap-1 shrink-0">
                              <button
                                type="button"
                                onClick={() => setGroupFormTarget(group)}
                                aria-label={`Edit group ${group.name}`}
                                title="Edit group"
                                className="p-1.5 text-nord-4 hover:text-nord-8 hover:bg-nord-2 rounded transition-colors"
                              >
                                <Pencil size={16} />
                              </button>
                              <button
                                type="button"
                                onClick={() => setDeleteGroupTarget(group)}
                                aria-label={`Delete group ${group.name}`}
                                title="Delete group"
                                className="p-1.5 text-nord-4 hover:text-nord-11 hover:bg-nord-2 rounded transition-colors"
                              >
                                <Trash2 size={16} />
                              </button>
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </section>
              </div>
            )}
          </>
        )}
      </main>

      {groupFormTarget && (
        <GroupFormModal
          group={groupFormTarget === 'new' ? null : groupFormTarget}
          modelAliases={modelAliases}
          onClose={() => setGroupFormTarget(null)}
          onSaved={() => {
            setGroupFormTarget(null);
            void fetchAll();
          }}
        />
      )}

      {deleteGroupTarget && (
        <DeleteConcurrencyGroupModal
          group={deleteGroupTarget}
          onClose={() => setDeleteGroupTarget(null)}
          onDeleted={() => {
            setDeleteGroupTarget(null);
            void fetchAll();
          }}
        />
      )}
    </div>
  );
}
