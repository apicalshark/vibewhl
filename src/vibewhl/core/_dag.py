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

    ordered_set = set(order)
    remaining = [node for node in ordered_nodes if node not in ordered_set]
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

    cycle_nodes = (
        cycle_path if cycle_path is not None else [*remaining, remaining[0]]
    )
    return TopologicalSortResult(order=order, cycle=cycle_nodes)
