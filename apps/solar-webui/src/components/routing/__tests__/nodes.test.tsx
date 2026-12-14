import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { ModelNode } from '@/components/routing/nodes';
import type { ModelNodeData } from '@/components/routing/graph';

// The node components only use Handle for edge anchoring; jsdom has no flow.
vi.mock('reactflow', () => ({
  Handle: () => null,
  Position: { Left: 'left', Right: 'right' },
}));

function data(overrides: Partial<ModelNodeData> = {}): ModelNodeData {
  return {
    kind: 'model',
    alias: 'qwen-7b',
    model: null,
    category: 'generation',
    hosts: 2,
    instances: 3,
    running: 3,
    inFlight: 3,
    users: [],
    expanded: false,
    ...overrides,
  };
}

function renderModel(overrides: Partial<ModelNodeData> = {}) {
  const props = { data: { ...data(overrides), dimmed: false, selected: false } };
  return render(<ModelNode {...(props as unknown as React.ComponentProps<typeof ModelNode>)} />);
}

describe('ModelNode concurrency labels', () => {
  it('renders name ×N for each API key', () => {
    renderModel({
      users: [
        { api_key_id: 'k1', label: 'team-alpha', count: 2 },
        { api_key_id: 'k2', label: 'team-beta', count: 1 },
      ],
    });

    expect(screen.getByText('team-alpha ×2')).toBeInTheDocument();
    expect(screen.getByText('team-beta ×1')).toBeInTheDocument();
  });

  it('labels management traffic explicitly instead of showing an empty name', () => {
    renderModel({ users: [{ api_key_id: null, label: 'management key', count: 1 }] });

    expect(screen.getByText('management key ×1')).toBeInTheDocument();
  });

  it('caps the chips at two and counts the rest', () => {
    renderModel({
      users: [
        { api_key_id: 'ka', label: 'a', count: 4 },
        { api_key_id: 'kb', label: 'b', count: 2 },
        { api_key_id: 'kc', label: 'c', count: 1 },
      ],
    });

    expect(screen.getByText('a ×4')).toBeInTheDocument();
    expect(screen.getByText('+1')).toBeInTheDocument();
    expect(screen.queryByText('c ×1')).not.toBeInTheDocument();
  });

  it('keys the chips on the API key id so equal display names do not collide', () => {
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => {});
    try {
      renderModel({
        users: [
          { api_key_id: 'k1', label: 'team', count: 2 },
          { api_key_id: 'k2', label: 'team', count: 2 },
        ],
      });

      expect(screen.getAllByText('team ×2')).toHaveLength(2);
      expect(consoleError.mock.calls.flat().join(' ')).not.toContain('same key');
    } finally {
      consoleError.mockRestore();
    }
  });

  it('keeps the full breakdown in the tooltip', () => {
    renderModel({
      users: [
        { api_key_id: 'ka', label: 'a', count: 4 },
        { api_key_id: 'kb', label: 'b', count: 2 },
        { api_key_id: 'kc', label: 'c', count: 1 },
      ],
    });

    const box = screen.getByText('qwen-7b').closest('[title]');
    expect(box?.getAttribute('title')).toContain('a ×4, b ×2, c ×1');
  });

  it('renders no user chips when nothing is in flight for the model', () => {
    renderModel({ users: [], inFlight: 0 });

    expect(screen.queryByText(/×/)).not.toBeInTheDocument();
  });
});
