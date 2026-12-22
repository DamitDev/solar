import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it } from 'vitest';
import { Navigation } from '@/components/Navigation';

function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <Navigation />
    </MemoryRouter>,
  );
}

describe('Navigation', () => {
  it('marks the Concurrency link active on the exact /concurrency path', () => {
    renderAt('/concurrency');
    expect(screen.getByRole('link', { name: 'Concurrency' })).toHaveClass('bg-nord-10');
  });

  it('does not mark the Concurrency link active on a nested path', () => {
    renderAt('/concurrency/other');
    expect(screen.getByRole('link', { name: 'Concurrency' })).not.toHaveClass('bg-nord-10');
  });
});
