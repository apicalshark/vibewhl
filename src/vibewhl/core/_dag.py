"""Shared priority-heap Kahn topological sort and 3-color DFS cycle detection."""

from __future__ import annotations

import heapq
from collections.abc import Callable, Hashable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Generic, TypeVar

NodeT = TypeVar("NodeT", bound=Hashable)


@dataclass(frozen=True, slots=True)
class TopologicalSortResult(Generic[NodeT]):
    """Result of a cycle-checked topological sort.

    When the graph is acyclic, ``order`` contains all nodes in topological
    order and ``cycle`` is ``None``. When a cycle exists, ``order`` contains
    the acyclic prefix that was resolved before stalling and ``cycle`` holds
    a closed cycle path ``[n0, ..., n0]``.
    """

    order: list[NodeT]
    cycle: list[NodeT] | None = None


@dataclass(frozen=True, slots=True)
class TopologicalWavesResult(Generic[NodeT]):
    """Result of a cycle-checked topological wave partitioning.

    When the graph is acyclic, ``waves`` contains deterministic dependency-free
    node groups that can execute concurrently within each wave and sequentially
    across waves, and ``cycle`` is ``None``. When a cycle exists, ``waves``
    holds the acyclic prefix waves resolved before stalling and ``cycle`` holds
    a closed cycle path ``[n0, ..., n0]``.
    """

    waves: list[list[NodeT]]
    cycle: list[NodeT] | None = None


def _extract_cycle(
    ordered_nodes: Sequence[NodeT],
    resolved_set: set[NodeT],
    adj: Mapping[NodeT, AbstractSet[NodeT]],
    index: Mapping[NodeT, int],
) -> list[NodeT]:
    remaining = [node for node in ordered_nodes if node not in resolved_set]
    rem_set = set(remaining)
    color: dict[NodeT, int] = {}
    stack: list[NodeT] = []
    cycle_path: list[NodeT] | None = None

    def _dfs(node: NodeT) -> list[NodeT] | None:
        color[node] = 1
        stack.append(node)
        for nxt in sorted(
            (n for n in adj.get(node, ()) if n in rem_set),
            key=lambda x: index[x],
        ):
            state = color.get(nxt, 0)
            if state == 0:
                found = _dfs(nxt)
                if found is not None:
                    return found
            elif state == 1:
                start = stack.index(nxt)
                return [*stack[start:], nxt]
        stack.pop()
        color[node] = 2
        return None

    for node in remaining:
        if color.get(node, 0) == 0:
            cycle_path = _dfs(node)
            if cycle_path is not None:
                break

    return cycle_path if cycle_path is not None else [*remaining, remaining[0]]


def topological_sort_with_cycle(
    nodes: Sequence[NodeT],
    adj: Mapping[NodeT, AbstractSet[NodeT]],
    deps: Mapping[NodeT, AbstractSet[NodeT]],
    *,
    priority: Callable[[NodeT], int] | None = None,
) -> TopologicalSortResult[NodeT]:
    """Run priority-heap Kahn topological sort with 3-color DFS cycle extraction.

    Nodes with zero remaining dependencies are popped from a min-heap ordered
    by ``(priority(node), index[node], node)``, where ``priority`` defaults to
    ``0`` and ``index[node]`` preserves the input ordering of ``nodes``.

    Caller-owned dependency sets in ``deps`` are copied internally and never
    mutated. If sorting stalls with unresolved nodes, a deterministic 3-color
    DFS extracts a cycle path with neighbors visited in ``index`` order,
    falling back to ``[*remaining, remaining[0]]`` if no back-edge is found.
    """
    ordered_nodes = list(nodes)
    index: dict[NodeT, int] = {node: i for i, node in enumerate(ordered_nodes)}
    remaining_deps: dict[NodeT, set[NodeT]] = {
        node: set(deps.get(node, ())) for node in ordered_nodes
    }

    def _node_priority(node: NodeT) -> int:
        return priority(node) if priority is not None else 0

    heap: list[tuple[int, int, NodeT]] = []
    for node in ordered_nodes:
        if not remaining_deps[node]:
            heapq.heappush(heap, (_node_priority(node), index[node], node))

    order: list[NodeT] = []
    while heap:
        _, _, node = heapq.heappop(heap)
        order.append(node)
        for nxt in adj.get(node, ()):
            nxt_deps = remaining_deps.get(nxt)
            if nxt_deps is None or node not in nxt_deps:
                continue
            nxt_deps.discard(node)
            if not nxt_deps:
                heapq.heappush(heap, (_node_priority(nxt), index[nxt], nxt))

    if len(order) == len(ordered_nodes):
        return TopologicalSortResult(order=order, cycle=None)

    cycle_nodes = _extract_cycle(ordered_nodes, set(order), adj, index)
    return TopologicalSortResult(order=order, cycle=cycle_nodes)


def topological_waves_with_cycle(
    nodes: Sequence[NodeT],
    adj: Mapping[NodeT, AbstractSet[NodeT]],
    deps: Mapping[NodeT, AbstractSet[NodeT]],
    *,
    priority: Callable[[NodeT], int] | None = None,
) -> TopologicalWavesResult[NodeT]:
    """Partition an acyclic graph into deterministic topological waves with cycle detection.

    Each wave contains all nodes whose dependencies were satisfied by strictly
    earlier waves, ordered deterministically by ``(priority(node), index[node], node)``.
    """
    ordered_nodes = list(nodes)
    index: dict[NodeT, int] = {node: i for i, node in enumerate(ordered_nodes)}
    remaining_deps: dict[NodeT, set[NodeT]] = {
        node: set(deps.get(node, ())) for node in ordered_nodes
    }

    def _sort_key(node: NodeT) -> tuple[int, int, NodeT]:
        return (priority(node) if priority is not None else 0, index[node], node)

    current = sorted(
        (node for node in ordered_nodes if not remaining_deps[node]),
        key=_sort_key,
    )
    waves: list[list[NodeT]] = []
    resolved: set[NodeT] = set()
    while current:
        waves.append(current)
        resolved.update(current)
        next_ready: list[NodeT] = []
        for node in current:
            for nxt in adj.get(node, ()):
                nxt_deps = remaining_deps.get(nxt)
                if nxt_deps is None or node not in nxt_deps:
                    continue
                nxt_deps.discard(node)
                if not nxt_deps:
                    next_ready.append(nxt)
        current = sorted(next_ready, key=_sort_key)

    if len(resolved) == len(ordered_nodes):
        return TopologicalWavesResult(waves=waves, cycle=None)

    cycle_nodes = _extract_cycle(ordered_nodes, resolved, adj, index)
    return TopologicalWavesResult(waves=waves, cycle=cycle_nodes)
