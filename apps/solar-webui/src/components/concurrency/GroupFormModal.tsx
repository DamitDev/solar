import { useState } from 'react';
import { Plus, Trash2, X } from 'lucide-react';
import solarClient from '@/api/client';
import type { ConcurrencyGroup } from '@/api/types';
import { extractApiError } from '@/lib/apiErrors';
import { ModelAliasInput } from './ModelAliasInput';

interface LimitRow {
  alias: string;
  limit: string;
}

function limitsToRows(limits: Record<string, number> | undefined): LimitRow[] {
  return Object.entries(limits ?? {}).map(([alias, limit]) => ({ alias, limit: String(limit) }));
}

function parseLimitRows(rows: LimitRow[]): { limits: Record<string, number>; error: string | null } {
  const limits: Record<string, number> = {};
  for (const row of rows) {
    const alias = row.alias.trim();
    const rawLimit = row.limit.trim();
    if (alias === '' && rawLimit === '') continue;
    if (alias === '') {
      return { limits: {}, error: 'Enter a model alias for each group limit.' };
    }
    if (Object.prototype.hasOwnProperty.call(limits, alias)) {
      return { limits: {}, error: `Duplicate limit for model "${alias}".` };
    }
    if (rawLimit === '') {
      return { limits: {}, error: `Limit for "${alias}" must be a positive whole number.` };
    }
    const limit = Number(rawLimit);
    if (!/^\d+$/.test(rawLimit) || !Number.isSafeInteger(limit) || limit <= 0) {
      return { limits: {}, error: `Limit for "${alias}" must be a positive whole number.` };
    }
    limits[alias] = limit;
  }
  return { limits, error: null };
}

interface GroupFormModalProps {
  /** null = create mode. */
  group: ConcurrencyGroup | null;
  modelAliases: string[];
  onClose: () => void;
  onSaved: () => void;
}

export function GroupFormModal({ group, modelAliases, onClose, onSaved }: GroupFormModalProps) {
  const [name, setName] = useState(group?.name ?? '');
  const [rows, setRows] = useState<LimitRow[]>(() => limitsToRows(group?.limits));
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const isEdit = group !== null;

  const addRow = () => setRows((current) => [...current, { alias: '', limit: '' }]);
  const updateRow = (index: number, patchValue: Partial<LimitRow>) =>
    setRows((current) => current.map((row, rowIndex) => (rowIndex === index ? { ...row, ...patchValue } : row)));
  const removeRow = (index: number) => setRows((current) => current.filter((_, rowIndex) => rowIndex !== index));

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmedName = name.trim();
    if (!trimmedName) {
      setError('Group name is required.');
      return;
    }
    const parsed = parseLimitRows(rows);
    if (parsed.error) {
      setError(parsed.error);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      if (group) {
        await solarClient.updateConcurrencyGroup(group.id, { name: trimmedName, limits: parsed.limits });
      } else {
        await solarClient.createConcurrencyGroup({ name: trimmedName, limits: parsed.limits });
      }
      onSaved();
    } catch (err) {
      setError(extractApiError(err).message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 bg-black bg-opacity-70 flex items-center justify-center z-50 p-4">
      <div className="bg-nord-1 rounded-lg shadow-2xl max-w-lg w-full border border-nord-3 max-h-[90vh] overflow-y-auto">
        <div className="flex items-center justify-between p-4 border-b border-nord-3">
          <h2 className="text-lg font-bold text-nord-6">{isEdit ? 'Edit group' : 'New group'}</h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close group dialog"
            className="p-1 hover:bg-nord-2 rounded transition-colors text-nord-4"
          >
            <X size={18} />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="p-4 space-y-4">
          {error && (
            <div
              role="alert"
              className="p-3 bg-nord-11 bg-opacity-20 text-nord-11 rounded-md text-sm border border-nord-11"
            >
              {error}
            </div>
          )}

          <div>
            <label htmlFor="concurrency-group-name" className="block text-sm font-medium text-nord-4 mb-1">
              Group name
            </label>
            <input
              id="concurrency-group-name"
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="team-alpha"
              className="w-full px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:outline-none focus:ring-2 focus:ring-nord-10"
            />
          </div>

          <div>
            <div className="flex items-center justify-between gap-2 mb-2">
              <span className="text-sm font-medium text-nord-4">Model limits</span>
              <button
                type="button"
                onClick={addRow}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-nord-3 text-nord-4 hover:text-nord-6 transition-colors text-xs"
              >
                <Plus size={13} />
                Add limit
              </button>
            </div>
            {rows.length === 0 ? (
              <p className="text-xs text-nord-4">
                No limits configured. Keys in this group are unlimited unless they have a per-key override.
              </p>
            ) : (
              <div className="space-y-2">
                {rows.map((row, index) => (
                  <div key={index} className="flex items-center gap-2">
                    <ModelAliasInput
                      value={row.alias}
                      onChange={(value) => updateRow(index, { alias: value })}
                      suggestions={modelAliases}
                      placeholder="Model alias"
                      ariaLabel={`Group limit model ${index + 1}`}
                    />
                    <input
                      type="number"
                      value={row.limit}
                      onChange={(e) => updateRow(index, { limit: e.target.value })}
                      placeholder="Limit"
                      aria-label={`Group limit value ${index + 1}`}
                      className="w-24 px-3 py-2 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:outline-none focus:ring-2 focus:ring-nord-10"
                    />
                    <button
                      type="button"
                      onClick={() => removeRow(index)}
                      aria-label={`Remove limit ${index + 1}`}
                      title="Remove limit"
                      className="p-2 rounded hover:bg-nord-3 text-nord-4 hover:text-nord-11 transition-colors"
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>
                ))}
              </div>
            )}
            <p className="text-xs text-nord-4 mt-1">
              Positive whole numbers only. Effective limit: key override &gt; group limit &gt; unlimited.
            </p>
          </div>

          <div className="flex gap-3 pt-2">
            <button
              type="button"
              onClick={onClose}
              disabled={loading}
              className="flex-1 px-4 py-2 bg-nord-3 text-nord-6 rounded-md hover:bg-nord-2 transition-colors disabled:opacity-50"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={loading}
              className="flex-1 px-4 py-2 bg-nord-10 text-nord-6 rounded-md hover:bg-nord-9 transition-colors disabled:opacity-50 font-medium"
            >
              {loading ? 'Saving...' : isEdit ? 'Save' : 'Create'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
