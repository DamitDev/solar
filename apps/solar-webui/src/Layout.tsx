import { Outlet } from 'react-router-dom';
import { Navigation } from './components/Navigation';
import { RoutingEventsProvider } from './context/RoutingEventsProvider';

export function Layout() {
  return (
    <RoutingEventsProvider>
      <div className="min-h-screen bg-nord-0">
        <Navigation />
        <Outlet />
      </div>
    </RoutingEventsProvider>
  );
}
