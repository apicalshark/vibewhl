"""Direct unit tests for the private core DAG helper ``vibewhl.core._dag``."""

from __future__ import annotations

from vibewhl import core
from vibewhl.core._dag import TopologicalSortResult, topological_sort_with_cycle


def _build_graph(
    nodes: list[str],
    edges: list[tuple[str, str]],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    adj: dict[str, set[str]] = {n: set() for n in nodes}
    deps: dict[str, set[str]] = {n: set() for n in nodes}
    for src, dst in edges:
        adj[src].add(dst)
        deps[dst].add(src)
    return adj, deps


def test_empty_and_single_node_graphs() -> None:
    empty = topological_sort_with_cycle([], {}, {})
    assert empty == TopologicalSortResult(order=[], cycle=None)

    adj, deps = _build_graph(["only"], [])
    single = topological_sort_with_cycle(["only"], adj, deps)
    assert single == TopologicalSortResult(order=["only"], cycle=None)


def test_priority_ordering_respects_dependencies() -> None:
    nodes = [
        ("bus", "aux_rev"),
        ("bus", "drums_bus"),
        ("track", "kick"),
        ("track", "snare"),
    ]
    adj: dict[tuple[str, str], set[tuple[str, str]]] = {n: set() for n in nodes}
    deps: dict[tuple[str, str], set[tuple[str, str]]] = {n: set() for n in nodes}
    # kick -> drums_bus -> aux_rev; snare is independent.
    adj[("track", "kick")].add(("bus", "drums_bus"))
    deps[("bus", "drums_bus")].add(("track", "kick"))
    adj[("bus", "drums_bus")].add(("bus", "aux_rev"))
    deps[("bus", "aux_rev")].add(("bus", "drums_bus"))

    def _priority(node: tuple[str, str]) -> int:
        kind, name = node
        if kind == "track":
            return 0
        return 2 if name.startswith("aux_") else 1

    result = topological_sort_with_cycle(nodes, adj, deps, priority=_priority)
    assert result.cycle is None
    assert result.order == [
        ("track", "kick"),
        ("track", "snare"),
        ("bus", "drums_bus"),
        ("bus", "aux_rev"),
    ]


def test_tie_breaking_by_insertion_index() -> None:
    # Reverse alphabetical insertion order to prove index wins over lexical order.
    nodes = ["zeta", "alpha", "mid", "beta"]
    adj, deps = _build_graph(nodes, [("zeta", "beta")])

    result = topological_sort_with_cycle(nodes, adj, deps)
    assert result.cycle is None
    assert result.order == ["zeta", "alpha", "mid", "beta"]

    # Equal priority from callback also preserves insertion index.
    result_prio = topological_sort_with_cycle(
        nodes, adj, deps, priority=lambda n: 1 if n in ("mid", "alpha") else 0
    )
    assert result_prio.cycle is None
    assert result_prio.order == ["zeta", "beta", "alpha", "mid"]


def test_cycle_extraction_with_prefix_and_deterministic_dfs() -> None:
    nodes = ["root", "a", "b", "c", "tail"]
    edges = [
        ("root", "a"),
        ("a", "c"),
        ("a", "b"),
        ("b", "c"),
        ("c", "a"),
        ("c", "tail"),
    ]
    adj, deps = _build_graph(nodes, edges)

    result = topological_sort_with_cycle(nodes, adj, deps)
    assert result.order == ["root"]
    # From 'a', neighbors in rem_set are ['b', 'c'] sorted by insertion index,
    # so DFS visits 'b' before 'c' and extracts a -> b -> c -> a.
    assert result.cycle == ["a", "b", "c", "a"]


def test_disconnected_subgraphs_acyclic_and_cyclic() -> None:
    nodes = ["a1", "a2", "b1", "b2", "c1"]
    adj, deps = _build_graph(nodes, [("a1", "a2"), ("b1", "b2")])

    acyclic = topological_sort_with_cycle(nodes, adj, deps)
    assert acyclic.cycle is None
    assert acyclic.order == ["a1", "a2", "b1", "b2", "c1"]

    # Add a cycle to component B while component A and C remain acyclic.
    adj["b2"].add("b1")
    deps["b1"].add("b2")

    cyclic = topological_sort_with_cycle(nodes, adj, deps)
    assert cyclic.order == ["a1", "a2", "c1"]
    assert cyclic.cycle == ["b1", "b2", "b1"]


def test_cycle_fallback_when_no_dfs_back_edge() -> None:
    # Degenerate inconsistent deps where nodes are blocked without adj edges.
    nodes = ["x", "y"]
    adj: dict[str, set[str]] = {"x": set(), "y": set()}
    deps: dict[str, set[str]] = {"x": {"y"}, "y": {"x"}}

    result = topological_sort_with_cycle(nodes, adj, deps)
    assert result.order == []
    assert result.cycle == ["x", "y", "x"]


def test_caller_deps_are_not_mutated() -> None:
    nodes = ["a", "b", "c"]
    adj, deps = _build_graph(nodes, [("a", "b"), ("b", "c")])
    original_deps = {k: set(v) for k, v in deps.items()}

    result = topological_sort_with_cycle(nodes, adj, deps)
    assert result.cycle is None
    assert result.order == ["a", "b", "c"]
    assert deps == original_deps


def test_dag_module_not_exported_from_core_package() -> None:
    assert "_dag" not in core.__all__
    assert "topological_sort_with_cycle" not in core.__all__
    assert "TopologicalSortResult" not in core.__all__
