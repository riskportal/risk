"""
tests/test_domain_coloring
~~~~~~~~~~~~~~~~~~~~~~~~~~
"""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from risk.network.plotter._utils.colors import (
    _arrange_domain_colors,
    _get_colors,
    _get_domain_ids_to_colors,
    _get_domain_neighbors,
    _to_oklab,
    to_rgba,
)


def make_graph(coordinates, domains):
    """
    Create the graph attributes needed for domain coloring.

    Args:
        coordinates: Node coordinates in displayed index order.
        domains: Domain IDs mapped to displayed node indices.

    Returns:
        SimpleNamespace: Graph data for the coloring helpers.
    """
    return SimpleNamespace(
        node_coordinates=np.asarray(coordinates, dtype=float).reshape(-1, 2),
        domain_id_to_displayed_node_ids_map=domains,
        network=SimpleNamespace(edges=[(0, len(coordinates) - 1)]),
    )


def weighted_cost(colors, neighbors):
    """
    Calculate the weighted perceptual cost of neighboring domain colors.

    Args:
        colors: Domain colors in insertion order.
        neighbors: Domain neighbor indices and weights.

    Returns:
        float: Total cost counting each neighbor link once.
    """
    lab = _to_oklab(colors)
    return sum(
        weight / (np.linalg.norm(lab[first] - lab[second]) + 0.02)
        for first, adjacent in enumerate(neighbors)
        for second, weight in adjacent.items()
        if first < second
    )


def test_neighbors_use_displayed_positions_not_edges():
    """Test that adjacent cells connect domains even without network edges."""
    graph = make_graph(
        [(0, 0), (1.1, 0), (1.1, 1.1), (50, 0)],
        {40: [0], 10: [1], 90: [2], 20: [3]},
    )
    assert _get_domain_neighbors(graph) == [
        {1: 1, 2: 1}, {0: 1, 2: 1}, {0: 1, 1: 1}, {},
    ]


def test_neighbors_count_distinct_cell_pairs():
    """Test that shared cells count once regardless of repeated nodes."""
    graph = make_graph(
        [(0, 0), (0.1, 0.1), (1.1, 0), (0.2, 0), (1.2, 0), (50, 0)],
        {8: [0, 1, 2], 3: [3, 4], 12: [5]},
    )
    # Two shared cells and their adjoining cell pair give three encounters.
    assert _get_domain_neighbors(graph) == [{1: 3}, {0: 3}, {}]


def test_neighbors_ignore_undisplayed_nodes():
    """Test that hidden nodes do not affect the spatial grid or adjacency."""
    graph = make_graph([(0, 0), (2, 0), (10000, 0)], {8: [0], 3: [1]})
    assert _get_domain_neighbors(graph) == [{}, {}]


def test_arrangement_preserves_palette_multiset():
    """Test that repeated palette entries and their alpha values are preserved."""
    colors = [(1, 0, 0, 0.5)] * 3 + [(0, 0, 1, 1)] * 2 + [(0, 1, 0, 1)]
    neighbors = [{other: 1 for other in range(6) if other != index} for index in range(6)]
    arranged = _arrange_domain_colors(colors, neighbors, 13)
    assert Counter(arranged) == Counter(colors)


def test_repeated_palette_entries_are_balanced():
    """Test that each available distinct color is used before repeating one."""
    colors = [(1, 0, 0, 1)] * 3 + [(0, 0, 1, 1)] * 2 + [(0, 1, 0, 1)]
    arranged = _arrange_domain_colors(colors, [{} for _ in colors], 13)
    assert len(set(arranged[:3])) == 3
    assert len(set(arranged[3:5])) == 2


def test_arrangement_is_deterministic_and_preserves_global_rng():
    """Test that arrangement uses only its seeded local random generator."""
    colors = [(value, 0, 1 - value, 1) for value in np.linspace(0, 1, 8)]
    neighbors = [{} for _ in colors]
    state = np.random.get_state()
    first = _arrange_domain_colors(colors, neighbors, 42)
    second = _arrange_domain_colors(colors, neighbors, 42)
    after = np.random.get_state()
    assert first == second
    assert state[0] == after[0]
    np.testing.assert_array_equal(state[1], after[1])
    assert state[2:] == after[2:]
    assert first != _arrange_domain_colors(colors, neighbors, 43)


def test_arrangement_improves_fixed_weighted_chain():
    """Test that rearrangement does not increase cost along a weighted chain."""
    colors = [(value, 0, 1 - value, 1) for value in np.linspace(0, 1, 8)]
    neighbors = [{} for _ in colors]
    for index in range(len(colors) - 1):
        neighbors[index][index + 1] = index + 1
        neighbors[index + 1][index] = index + 1
    arranged = _arrange_domain_colors(colors, neighbors, 888)
    assert weighted_cost(arranged, neighbors) <= weighted_cost(colors, neighbors)


@pytest.mark.parametrize("count", [0, 1, 4])
def test_empty_single_and_coincident_domains(count):
    """
    Test degenerate spatial layouts and their complete coloring path.

    Args:
        count: Number of single-node domains at the same coordinate.
    """
    graph = make_graph([(2, 2)] * count, {index: [index] for index in range(count)})
    neighbors = _get_domain_neighbors(graph)
    assert neighbors == [
        {other: 1 for other in range(count) if other != index}
        for index in range(count)
    ]
    sampled = _get_colors(graph.domain_id_to_displayed_node_ids_map)
    arranged = _get_domain_ids_to_colors(graph)
    assert Counter(arranged.values()) == Counter(sampled)


def test_oklab_reference_colors_and_alpha():
    """Test OKLab reference values and independence from alpha."""
    colors = [(0, 0, 0, 1), (1, 1, 1, 0), (1, 0, 0, 1), (1, 0, 0, 0)]
    lab = _to_oklab(colors)
    np.testing.assert_allclose(lab[0], [0, 0, 0], atol=1e-7)
    np.testing.assert_allclose(lab[1], [1, 0, 0], atol=1e-7)
    np.testing.assert_allclose(lab[2], [0.627955, 0.224863, 0.125846], atol=1e-6)
    np.testing.assert_array_equal(lab[2], lab[3])


def test_cmap_arrangement_precedes_overrides():
    """Test that overrides replace only their domain after spatial arrangement."""
    graph = make_graph([(0, 0), (1, 0), (2, 0), (50, 0)], {8: [0], 3: [1], 5: [2], 1: [3]})
    sampled = _get_colors(graph.domain_id_to_displayed_node_ids_map, random_seed=12)
    expected = _arrange_domain_colors(sampled, _get_domain_neighbors(graph), 12)
    actual = _get_domain_ids_to_colors(graph, ids_to_colors={3: "black"}, random_seed=12)
    for index, domain in enumerate(graph.domain_id_to_displayed_node_ids_map):
        np.testing.assert_array_equal(actual[domain], to_rgba("black") if domain == 3 else expected[index])


@pytest.mark.parametrize("color", ["red", [(1, 0, 0, 1), (0, 0, 1, 0.5)]])
def test_explicit_colors_and_overrides_are_unchanged(color):
    """
    Test explicit colors without requiring any spatial graph attributes.

    Args:
        color: A single color or a list of colors for the domains.
    """
    graph = SimpleNamespace(domain_id_to_displayed_node_ids_map={8: [0], 3: [1]})
    expected = _get_colors(graph.domain_id_to_displayed_node_ids_map, color=color)
    actual = _get_domain_ids_to_colors(graph, color=color, ids_to_colors={3: "green"})
    np.testing.assert_array_equal(actual[8], expected[0])
    np.testing.assert_array_equal(actual[3], to_rgba("green"))
