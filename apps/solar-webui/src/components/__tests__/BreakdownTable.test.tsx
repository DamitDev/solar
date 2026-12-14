import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { BreakdownRow, BreakdownTable } from '../gateway/BreakdownTable';

const rows: BreakdownRow[] = [
  {
    id: 'b',
    label: 'qwen3.6:35b',
    completed: 5,
    token_in: 900,
    token_cached: 600,
    token_out: 100,
    avg_duration_s: 12.5,
  },
  {
    id: 'a',
    label: 'iris-bert:110m',
    completed: 50,
    token_in: 100,
    token_cached: 0,
    token_out: 50,
    avg_duration_s: 0.09,
  },
  {
    id: 'c',
    label: 'solver-v4:9b',
    completed: 12,
    token_in: 500,
    token_cached: 200,
    token_out: 400,
    avg_duration_s: 24.61,
  },
];

function labelColumn(): string[] {
  const body = screen.getAllByRole('rowgroup')[1];
  return within(body)
    .getAllByRole('row')
    .map((row) => within(row).getAllByRole('cell')[0].textContent ?? '');
}

describe('BreakdownTable', () => {
  it('defaults to alphabetical order by label', () => {
    render(<BreakdownTable title="By Model" labelHeading="Model" rows={rows} />);

    expect(labelColumn()).toEqual(['iris-bert:110m', 'qwen3.6:35b', 'solver-v4:9b']);
  });

  it('marks the active sort column for assistive tech', () => {
    render(<BreakdownTable title="By Model" labelHeading="Model" rows={rows} />);

    expect(screen.getByRole('columnheader', { name: /Model/ })).toHaveAttribute('aria-sort', 'ascending');
    expect(screen.getByRole('columnheader', { name: /Completed/ })).toHaveAttribute('aria-sort', 'none');
  });

  it('reverses the label order when the same header is clicked twice', async () => {
    const user = userEvent.setup();
    render(<BreakdownTable title="By Model" labelHeading="Model" rows={rows} />);

    await user.click(screen.getByRole('button', { name: /Model/ }));

    expect(labelColumn()).toEqual(['solver-v4:9b', 'qwen3.6:35b', 'iris-bert:110m']);
  });

  it('sorts a numeric column from the largest value down on first click', async () => {
    const user = userEvent.setup();
    render(<BreakdownTable title="By Model" labelHeading="Model" rows={rows} />);

    await user.click(screen.getByRole('button', { name: /Completed/ }));

    expect(labelColumn()).toEqual(['iris-bert:110m', 'solver-v4:9b', 'qwen3.6:35b']);
  });

  it('sorts by duration', async () => {
    const user = userEvent.setup();
    render(<BreakdownTable title="By Model" labelHeading="Model" rows={rows} />);

    await user.click(screen.getByRole('button', { name: /Duration/ }));

    expect(labelColumn()).toEqual(['solver-v4:9b', 'qwen3.6:35b', 'iris-bert:110m']);
  });

  it('keeps the hit ratio column out of the By Model table', () => {
    render(<BreakdownTable title="By Model" labelHeading="Model" rows={rows} />);

    expect(screen.queryByRole('columnheader', { name: /Hit ratio/ })).not.toBeInTheDocument();
  });

  it('keeps the hit ratio column out of the By Host table', () => {
    render(<BreakdownTable title="By Host" labelHeading="Host" rows={rows} />);

    expect(screen.queryByRole('columnheader', { name: /Hit ratio/ })).not.toBeInTheDocument();
  });

  it('summarises row count and completed total', () => {
    render(<BreakdownTable title="By Host" labelHeading="Host" rows={rows} />);

    expect(screen.getByText('3 rows • 67 completed')).toBeInTheDocument();
  });

  it('shows an empty state and no summary without rows', () => {
    render(<BreakdownTable title="By Host" labelHeading="Host" rows={[]} />);

    expect(screen.getByText('No data')).toBeInTheDocument();
    expect(screen.queryByText(/completed/)).not.toBeInTheDocument();
  });
});

/** By User rows carrying the measured denominator the ratio divides by. */
const userRows: BreakdownRow[] = [
  {
    id: 'u1',
    label: 'alice',
    endpoint_label: 'UI Test Endpoint',
    completed: 3,
    // 200 of this input came from a row whose cache split was never
    // attributed, so only 500 of the 700 prompt tokens are measured.
    token_in: 700,
    token_in_measured: 500,
    token_cached: 300,
    token_out: 100,
    avg_duration_s: 1.5,
  },
  {
    id: 'u2',
    label: 'bob',
    endpoint_label: 'UI Test Endpoint',
    completed: 2,
    token_in: 400,
    token_in_measured: 400,
    token_cached: 0, // cache-aware, nothing hit: a real 0%
    token_out: 50,
    avg_duration_s: 2.5,
  },
  {
    id: 'u3',
    label: 'carol',
    completed: 1,
    token_in: 200,
    token_in_measured: 0, // no cache-aware success: the ratio is unknown
    token_cached: 0,
    token_out: 20,
    avg_duration_s: 0.5,
  },
];

function headerLabels(): string[] {
  return screen.getAllByRole('columnheader').map((h) => h.textContent?.trim() ?? '');
}

/** Text of the cell under the header matching `headerRe`, in the row labelled `label`. */
function cellUnder(label: string, headerRe: RegExp): string {
  const body = screen.getAllByRole('rowgroup')[1];
  const index = headerLabels().findIndex((h) => headerRe.test(h));
  const row = within(body)
    .getAllByRole('row')
    .find((r) => within(r).getAllByRole('cell')[0].textContent?.trim() === label);
  if (!row) throw new Error(`row ${label} not found`);
  return within(row).getAllByRole('cell')[index].textContent?.trim() ?? '';
}

describe('BreakdownTable hit ratio', () => {
  it('sits between Output and Tokens', () => {
    render(<BreakdownTable title="By User" labelHeading="User" rows={userRows} showEndpoint showHitRatio showTokens />);

    const headers = headerLabels();
    expect(headers.indexOf('Endpoint')).toBe(0);
    expect(headers.indexOf('Hit ratio')).toBe(headers.indexOf('Output') + 1);
    expect(headers.indexOf('Hit ratio')).toBe(headers.indexOf('Tokens') - 1);
  });

  it('divides cached tokens by the measured denominator, not the full input', () => {
    render(<BreakdownTable title="By User" labelHeading="User" rows={userRows} showHitRatio />);

    // 300 / 500 measured. Over the full input it would read 300 / 700 = 42.9%.
    expect(cellUnder('alice', /Hit ratio/)).toBe('60.0%');
  });

  it('renders a cache-aware key with no hits as 0.0%', () => {
    render(<BreakdownTable title="By User" labelHeading="User" rows={userRows} showHitRatio />);

    expect(cellUnder('bob', /Hit ratio/)).toBe('0.0%');
  });

  it('renders a dash when the key has no measured denominator', () => {
    render(<BreakdownTable title="By User" labelHeading="User" rows={userRows} showHitRatio />);

    expect(cellUnder('carol', /Hit ratio/)).toBe('—');
  });

  it('sorts the ratio numerically and keeps unmeasured rows last', async () => {
    const user = userEvent.setup();
    render(<BreakdownTable title="By User" labelHeading="User" rows={userRows} showHitRatio />);

    await user.click(screen.getByRole('button', { name: /Hit ratio/ }));
    expect(labelColumn()).toEqual(['alice', 'bob', 'carol']);

    await user.click(screen.getByRole('button', { name: /Hit ratio/ }));
    expect(labelColumn()).toEqual(['bob', 'alice', 'carol']);
  });
});
