import type { ReactNode } from 'react';
import { render, screen } from '@testing-library/react';
import { RouterProvider, createMemoryRouter } from 'react-router-dom';
import { describe, expect, it, vi } from 'vitest';
import { appRoutes } from '@/routes';

vi.mock('@/context/RoutingEventsProvider', () => ({
  RoutingEventsProvider: ({ children }: { children: ReactNode }) => <>{children}</>,
}));

vi.mock('@/components/concurrency/ConcurrencyPage', () => ({
  ConcurrencyPage: () => <div>Concurrency page probe</div>,
}));

function renderAt(path: string) {
  const router = createMemoryRouter(appRoutes, { initialEntries: [path] });
  return render(<RouterProvider router={router} />);
}

describe('App routes', () => {
  it('renders the concurrency page at /concurrency and marks its nav item active', async () => {
    renderAt('/concurrency');

    expect(await screen.findByText('Concurrency page probe')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Concurrency' })).toHaveClass('bg-nord-10');
  });
});
