"""
tests/test_export_validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""

import json

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from risk.cluster._community import _create_percentile_limited_subgraph
from risk.network.graph._summary import Summary
from risk.network.graph.api import GraphAPI


def test_summary_json_preserves_small_probabilities_and_nulls(tmp_path):
    """Test that JSON retains tiny probabilities, text, counts, and missing values."""
    summary = Summary(None, None, None)
    summary._summary_cache = pd.DataFrame(
        {
            "Annotation": ["RNA/β", "missing", "infinite"],
            "Matched Count": [2, 0, 0],
            "Raw Enrichment P-value": [1.234567890123456e-100, np.nan, np.inf],
            "Raw Enrichment Q-value": [9.876543210987654e-20, 1.0, -np.inf],
        }
    )
    path = tmp_path / "summary.json"
    summary.to_json(path)
    records = json.loads(path.read_text(encoding="utf-8"))

    assert records[0] == summary._summary_cache.iloc[0].to_dict()
    assert records[1]["Raw Enrichment P-value"] is None
    assert records[2]["Raw Enrichment P-value"] is None
    assert records[2]["Raw Enrichment Q-value"] is None
    assert summary._summary_cache.iloc[0]["Raw Enrichment P-value"] > 0


@pytest.mark.parametrize("name", ["pval_cutoff", "fdr_cutoff", "display_prune_threshold"])
@pytest.mark.parametrize("value", [-0.1, 1.1, np.nan, np.inf, -np.inf])
def test_load_graph_rejects_invalid_probability_settings(name, value):
    """Test that invalid settings fail before analysis or parameter logging."""
    with pytest.raises(ValueError, match=name):
        GraphAPI().load_graph(None, None, None, **{name: value})


@pytest.mark.parametrize("value", [0, -0.1, 1.1, np.nan, np.inf, -np.inf])
def test_edge_filter_rejects_invalid_fractions(value):
    """Test that invalid fractions cannot silently slice the edge list."""
    graph = nx.Graph()
    graph.add_edge(0, 1, length=1.0)
    with pytest.raises(ValueError, match="fraction_shortest_edges"):
        _create_percentile_limited_subgraph(graph, value)


@pytest.mark.parametrize("value, expected_edges", [(0.5, [(0, 1)]), (1.0, [(0, 1), (1, 2)])])
def test_edge_filter_keeps_valid_fraction_behavior(value, expected_edges):
    """Test that valid fractions retain the shortest edges as before."""
    graph = nx.Graph()
    graph.add_edge(0, 1, length=1.0)
    graph.add_edge(1, 2, length=2.0)
    result = _create_percentile_limited_subgraph(graph, value)
    assert list(result.edges) == expected_edges
