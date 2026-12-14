import type { Edge } from 'reactflow';
import { FlowGraph } from './graph';

export const EDGE_COLORS = { idle: '#434C5E', ready: '#4C566A', active: '#88C0D0' } as const;

/** The subset of the trace state edge styling needs. */
export interface TracedEdges {
  edges: Set<string>;
}

/** What the edge component needs beyond geometry. */
export interface RoutingEdgeData {
  /** Arrowhead size at the target box, or 0 when the hop is quiet. */
  headSize: number;
  /** Fill for that head; matches the stroke of the busiest hop into the box. */
  headColor?: string;
  dimmed: boolean;
}

/**
 * Arrowhead size for a box that `total` requests are entering.
 *
 * Every edge into a box lands on the same centred port, so the box shows one
 * arrowhead; sizing it by the traffic behind it is what makes a merge read as a
 * busy bundle instead of as five hairlines meeting at a dot.
 */
export function headSizeFor(total: number): number {
  if (total <= 1) return 11;
  if (total <= 3) return 14;
  if (total <= 7) return 17;
  return 20;
}

/**
 * Turns the logical graph into React Flow edges.
 *
 * The head is drawn by the edge rather than by an SVG marker, for two reasons:
 * its size follows the target box's total traffic (a per-edge marker knows only
 * its own edge), and a marker scales with the stroke width, so the busiest hop
 * used to get the biggest head. Direction on quiet hops stays implied by the
 * column order, so a quiet graph does not turn into a thicket of arrows.
 */
export function toFlowEdges(graph: FlowGraph, trace: TracedEdges | null): Edge[] {
  // Traffic arriving at each box, so its one arrowhead can reflect the bundle,
  // plus the stroke of the hop carrying most of it: every edge into the box
  // draws the same head at the same point, so the colour has to be decided here
  // rather than by whichever edge happens to render last.
  const arriving = new Map<string, number>();
  const busiest = new Map<string, { inFlight: number; color: string }>();
  for (const edge of graph.edges) {
    arriving.set(edge.target, (arriving.get(edge.target) ?? 0) + edge.inFlight);
    const color = edge.tone === 'active' ? EDGE_COLORS.active : (edge.color ?? EDGE_COLORS[edge.tone]);
    const current = busiest.get(edge.target);
    if (!current || edge.inFlight > current.inFlight) {
      busiest.set(edge.target, { inFlight: edge.inFlight, color });
    }
  }

  return graph.edges.map((edge) => {
    const traced = trace ? trace.edges.has(edge.id) : true;
    // Quiet hops keep the endpoint's colour so a lane stays identifiable; a
    // busy one switches to the status colour, which matters more.
    const stroke = edge.tone === 'active' ? EDGE_COLORS.active : (edge.color ?? EDGE_COLORS[edge.tone]);
    const label =
      edge.inFlight > 0
        ? String(edge.inFlight)
        : edge.multiplicity && edge.multiplicity > 1
          ? `×${edge.multiplicity}`
          : undefined;

    const data: RoutingEdgeData = {
      headSize: edge.tone === 'active' ? headSizeFor(arriving.get(edge.target) ?? 0) : 0,
      headColor: busiest.get(edge.target)?.color ?? stroke,
      dimmed: !traced,
    };

    return {
      id: edge.id,
      type: 'routing',
      source: edge.source,
      target: edge.target,
      data,
      animated: edge.tone === 'active' && traced,
      label,
      style: {
        stroke,
        strokeWidth: edge.tone === 'active' ? Math.min(4, 1.5 + edge.inFlight * 0.5) : 1,
        strokeDasharray: edge.tone === 'idle' ? '4 4' : undefined,
        opacity: traced ? 1 : 0.1,
      },
    };
  });
}
