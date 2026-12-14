import { describe, expect, it } from 'vitest';
import { headSizeFor, toFlowEdges } from '../routing/flowEdges';
import { FlowGraph, FlowGraphEdge } from '../routing/graph';

function edge(
  id: string,
  source: string,
  target: string,
  inFlight = 0,
  tone: FlowGraphEdge['tone'] = 'ready',
): FlowGraphEdge {
  return { id, source, target, inFlight, tone };
}

function graphOf(edges: FlowGraphEdge[]): FlowGraph {
  return {
    nodes: [
      { id: 'endpoint:a', kind: 'endpoint', width: 180, height: 54, data: {} } as never,
      { id: 'gateway', kind: 'gateway', width: 180, height: 96, data: {} } as never,
      { id: 'endpoint:b', kind: 'endpoint', width: 180, height: 54, data: {} } as never,
    ],
    edges,
    aliases: [],
    instanceCount: 0,
    aliasByInstance: new Map(),
    shownHosts: new Map(),
  };
}

describe('toFlowEdges', () => {
  it('leaves every edge on the default centred port, so a bundle merges', () => {
    const edges = toFlowEdges(
      graphOf([edge('a->g', 'endpoint:a', 'gateway', 2, 'active'), edge('b->g', 'endpoint:b', 'gateway', 3, 'active')]),
      null,
    );

    expect(edges.every((item) => item.targetHandle === undefined && item.sourceHandle === undefined)).toBe(true);
  });

  it('sizes a box arrowhead by all the traffic arriving at it, not by one edge', () => {
    const edges = toFlowEdges(
      graphOf([edge('a->g', 'endpoint:a', 'gateway', 2, 'active'), edge('b->g', 'endpoint:b', 'gateway', 3, 'active')]),
      null,
    );

    const sizes = edges.map((item) => (item.data as { headSize: number }).headSize);
    expect(sizes[0]).toBe(headSizeFor(5));
    expect(sizes[1]).toBe(headSizeFor(5));
    expect(sizes[0]).toBeGreaterThan(headSizeFor(1));
  });

  it('draws no head on a quiet hop', () => {
    const [quiet] = toFlowEdges(graphOf([edge('a->g', 'endpoint:a', 'gateway')]), null);

    expect((quiet.data as { headSize: number }).headSize).toBe(0);
  });

  it('matches the head to the stroke and dims it with a trace', () => {
    const edges = toFlowEdges(graphOf([edge('a->g', 'endpoint:a', 'gateway', 4, 'active')]), {
      edges: new Set<string>(),
    });

    expect((edges[0].data as { headColor: string }).headColor).toBe('#88C0D0');
    expect((edges[0].data as { dimmed: boolean }).dimmed).toBe(true);
  });
});

describe('headSizeFor', () => {
  it('grows with the bundle, then stops growing', () => {
    expect(headSizeFor(1)).toBeLessThan(headSizeFor(2));
    expect(headSizeFor(3)).toBeLessThan(headSizeFor(4));
    expect(headSizeFor(7)).toBeLessThan(headSizeFor(8));
    expect(headSizeFor(40)).toBe(headSizeFor(8));
  });
});
