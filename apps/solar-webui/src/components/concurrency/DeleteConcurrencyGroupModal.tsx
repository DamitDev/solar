import { useState } from 'react';
import { X } from 'lucide-react';
import solarClient from '@/api/client';
import type { ConcurrencyGroup } from '@/api/types';
import { extractApiError } from '@/lib/apiErrors';

interface DeleteConcurrencyGroupModalProps {
  group: ConcurrencyGroup;
  onClose: () => void;
  onDeleted: () => void;
}

export function DeleteConcurrencyGroupModal({ group, onClose, onDeleted }: DeleteConcurrencyGroupModalProps) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleDelete = async () => {
    setLoading(true);
    setError(null);
    try {
      await solarClient.deleteConcurrencyGroup(group.id);
      onDeleted();
    } catch (err) {
      setError(extractApiError(err).message);
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 bg-black bg-opacity-70 flex items-center justify-center z-50 p-4">
      <div className="bg-nord-1 rounded-lg shadow-2xl max-w-md w-full border border-nord-3">
        <div className="flex items-center justify-between p-4 border-b border-nord-3">
          <h2 className="text-lg font-bold text-nord-6">Delete concurrency group</h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close delete group dialog"
            className="p-1 hover:bg-nord-2 rounded transition-colors text-nord-4"
          >
            <X size={18} />
          </button>
        </div>

        <div className="p-4 space-y-4">
          <p className="text-sm text-nord-4">
            Delete <code className="text-nord-6">{group.name}</code>?
          </p>
          <p className="text-sm text-nord-4">
            Keys in this group lose its limits and become unlimited unless they have their own per-key overrides. This
            cannot be undone.
          </p>

          {error && (
            <p role="alert" className="text-sm text-nord-11">
              {error}
            </p>
          )}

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
              type="button"
              onClick={handleDelete}
              disabled={loading}
              className="flex-1 px-4 py-2 bg-nord-11 text-nord-6 rounded-md hover:bg-nord-10 transition-colors disabled:opacity-50 font-medium"
            >
              {loading ? 'Deleting...' : 'Delete'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
