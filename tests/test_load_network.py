"""
tests/test_load_network
~~~~~~~~~~~~~~~~~~~~~~~
"""

import json
import os
import pickle
import sys

import networkx as nx
import numpy as np
import pytest


@pytest.mark.parametrize("verbose_setting", [True, False])
def test_initialize_risk(risk, verbose_setting):
    """
    Test RISK instance initialization with verbose parameter.

    Args:
        risk: Factory fixture that returns a configured RISK instance.
        verbose_setting: Boolean value to set verbosity of the RISK instance.
    """
    try:
        risk_instance = risk(verbose=verbose_setting)
        assert risk_instance is not None
    except Exception:
        pytest.fail(f"RISK failed to initialize with verbose={verbose_setting}")


def test_missing_network_file(risk_obj):
    """
    Test loading a missing network file.

    Args:
        risk_obj: The RISK object instance used for loading the network.
    """
    with pytest.raises(FileNotFoundError):
        risk_obj.load_network_cytoscape(
            filepath="missing_file.cys", source_label="source", target_label="target"
        )


def test_load_network_cytoscape(risk_obj, data_path):
    """
    Test loading a Cytoscape network from a .cys file.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        data_path: The base path to the directory containing the Cytoscape file.
    """
    cys_file = data_path / "cytoscape" / "michaelis_2023.cys"
    network = risk_obj.load_network_cytoscape(
        filepath=str(cys_file), source_label="source", target_label="target", view_name=""
    )

    assert network is not None
    assert len(network.nodes) > 0  # Check that the network has nodes
    assert len(network.edges) > 0  # Check that the network has edges


def test_load_network_cytoscape_nested_alias_resolution(risk_obj, data_path):
    """
    Test loading a Cytoscape network where edge endpoints require alias resolution.
    The luck_2020_brain_cerebellum session stores edge endpoints as numeric IDs while
    the active view uses ENSG labels. The loader should resolve aliases and load without
    crashing.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        data_path: The base path to the directory containing the Cytoscape file.
    """
    cys_file = data_path / "cytoscape" / "luck_2020_brain_cerebellum.cys"
    network = risk_obj.load_network_cytoscape(
        filepath=str(cys_file), source_label="source", target_label="target", view_name=""
    )

    assert network is not None
    assert len(network.nodes) > 0
    assert len(network.edges) > 0

    labels = [attrs["label"] for _, attrs in network.nodes(data=True)]
    assert any(
        isinstance(label, str) and label.startswith("ENSG") for label in labels
    ), "Expected ENSG labels from the active view."
    assert not any(
        isinstance(label, str) and label.isdigit() for label in labels
    ), "Node labels should resolve to view labels, not numeric edge IDs."


def test_load_network_cyjs(risk_obj, data_path):
    """
    Test loading a Cytoscape JSON network from a .cyjs file.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        data_path: The base path to the directory containing the Cytoscape JSON file.
    """
    cyjs_file = data_path / "cyjs" / "michaelis_2023.cyjs"
    network = risk_obj.load_network_cyjs(
        filepath=str(cyjs_file), source_label="source", target_label="target"
    )

    assert network is not None
    assert len(network.nodes) > 0  # Check that the network has nodes
    assert len(network.edges) > 0  # Check that the network has edges


@pytest.mark.parametrize(
    "labels, error",
    [
        (["A", "B", "A"], "Duplicate node ID 'A'"),
        (["A", "C"], "Undefined node ID 'B'"),
        (["B", "C"], "Undefined node ID 'A'"),
    ],
)
def test_load_network_cyjs_rejects_invalid_node_ids(risk_obj, tmp_path, labels, error):
    """
    Test that each endpoint of a Cytoscape edge must have exactly one position.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        tmp_path: Directory for the Cytoscape JSON file.
        labels: Node IDs defined in the file.
        error: Expected error message.
    """
    nodes = [
        {"data": {"id": label}, "position": {"x": i, "y": 0}} for i, label in enumerate(labels)
    ]
    edges = [{"data": {"source": "A", "target": "B"}}]
    path = tmp_path / "network.cyjs"
    path.write_text(json.dumps({"elements": {"nodes": nodes, "edges": edges}}))

    with pytest.raises(ValueError, match=error):
        risk_obj.load_network_cyjs(filepath=str(path))


def test_load_network_gpickle(risk_obj, data_path):
    """
    Test loading a network from a .gpickle file.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        data_path: The base path to the directory containing the gpickle file.
    """
    gpickle_file = data_path / "gpickle" / "michaelis_2023.gpickle"
    network = risk_obj.load_network_gpickle(filepath=str(gpickle_file))

    assert network is not None
    assert len(network.nodes) > 0  # Check that the network has nodes
    assert len(network.edges) > 0  # Check that the network has edges


def test_load_network_networkx(risk_obj, dummy_network):
    """
    Test loading a network from a NetworkX graph object.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        dummy_network: The NetworkX graph object to be loaded into the RISK network.
    """
    network = risk_obj.load_network_networkx(network=dummy_network)

    assert network is not None
    assert len(network.nodes) > 0  # Check that the graph has nodes
    assert len(network.edges) > 0  # Check that the graph has edges
    for node in network.nodes:
        assert node in network.nodes

    for edge in network.edges:
        assert edge in network.edges


def test_round_trip_io(risk_obj):
    """
    Test saving and loading a small graph using the io module.

    Args:
        risk_obj: The RISK object instance used for loading the network.
    """
    G = nx.Graph()
    G.add_edges_from([(0, 1), (1, 2)])
    G.nodes[0]["x"] = 0.0
    G.nodes[0]["y"] = 0.0
    G.nodes[1]["x"] = 1.0
    G.nodes[1]["y"] = 1.0
    G.nodes[2]["x"] = 2.0
    G.nodes[2]["y"] = 2.0

    tmp_dir = os.path.join("data", "tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    tmp_path = os.path.join(tmp_dir, "test_round_trip_io.gpickle")

    try:
        with open(tmp_path, "wb") as f:
            pickle.dump(G, f)

        G_loaded = risk_obj.load_network_gpickle(filepath=tmp_path)

        # Graph structure should survive a simple pickle round-trip via loader.
        assert set(G.nodes()) == set(G_loaded.nodes())
        assert set(G.edges()) == set(G_loaded.edges())

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_node_positions_constant_after_networkx_load(risk_obj, dummy_network):
    """
    Test that the original network retains its node positions ('x' and 'y') after being passed to
    the loading function.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        dummy_network: The NetworkX graph object to be loaded into the RISK network.
    """
    original_positions = {
        node: (dummy_network.nodes[node]["x"], dummy_network.nodes[node]["y"])
        for node in dummy_network.nodes
    }
    _ = risk_obj.load_network_networkx(network=dummy_network)

    for node in dummy_network.nodes:
        assert (
            "x" in dummy_network.nodes[node]
        ), f"Original node {node} missing 'x' attribute after loading"
        assert (
            "y" in dummy_network.nodes[node]
        ), f"Original node {node} missing 'y' attribute after loading"
        assert (
            dummy_network.nodes[node]["x"] == original_positions[node][0]
        ), f"Original node {node} 'x' position changed"
        assert (
            dummy_network.nodes[node]["y"] == original_positions[node][1]
        ), f"Original node {node} 'y' position changed"


def test_attribute_fallback_mechanism(risk_obj, data_path):
    """
    Test attribute fallback mechanism by assigning 'x' and 'y' as 'pos' and
    using 'label' as the node ID after loading two networks with different configurations.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        data_path: Path to the data directory containing the network files.
    """
    # Load the original network from the Cytoscape file with sphere set to False
    network_file = data_path / "cytoscape" / "michaelis_2023.cys"
    cytoscape_network = risk_obj.load_network_cytoscape(
        filepath=str(network_file),
        source_label="source",
        target_label="target",
        view_name="",
        compute_sphere=False,
        surface_depth=0.1,
        min_edges_per_node=0,
    )

    # Track the original node labels in the label order (before modifying the network)
    label_order = []
    # Modify the cytoscape_network by converting 'x' and 'y' to 'pos' and using 'label' as the node ID
    for node in list(cytoscape_network.nodes):
        attrs = cytoscape_network.nodes[node]
        # Assign 'x' and 'y' as 'pos' tuple and remove 'x' and 'y'
        if "x" in attrs and "y" in attrs:
            attrs["pos"] = (attrs.pop("x"), attrs.pop("y"))

        # Assign the 'label' attribute to the node ID and store the old node label in label_order
        label_order.append(attrs["label"])  # Store the original node ID label
        if "label" in attrs:
            new_node_id = attrs.pop("label")
            nx.relabel_nodes(cytoscape_network, {node: new_node_id}, copy=False)

    # Load the modified network with the sphere calculation disabled to preserve node positions
    network = risk_obj.load_network_networkx(
        network=cytoscape_network,
        compute_sphere=False,
        surface_depth=0.1,
        min_edges_per_node=0,
    )

    # Test the fallback mechanism for 'pos' -> 'x' and 'y' and ensure the new node 'label' matches the old node IDs
    for index, (node, attrs) in enumerate(network.nodes(data=True)):
        # Check that 'x' and 'y' are correctly extracted from 'pos'
        assert "x" in attrs, f"Node {node} is missing 'x' after fallback."
        assert "y" in attrs, f"Node {node} is missing 'y' after fallback."
        # Check that the 'pos' tuple was converted correctly to 'x' and 'y'
        assert "pos" in attrs
        assert attrs["x"] == attrs["pos"][0], f"Node {node} 'x' not correctly extracted from 'pos'."
        assert attrs["y"] == attrs["pos"][1], f"Node {node} 'y' not correctly extracted from 'pos'."
        # Check if the reloaded node's 'label' matches the original node ID
        expected_node_id = label_order[index]
        assert (
            attrs["label"] == expected_node_id
        ), f"Node {node} 'label' doesn't match the expected node ID {expected_node_id}."


@pytest.mark.parametrize("min_edges", [1, 5, 10])
def test_load_network_min_edges(risk_obj, data_path, min_edges):
    """
    Test loading a Cytoscape network with varying min_edges_per_node using canonical k-core pruning.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        data_path: The base path to the directory containing the Cytoscape file.
        min_edges: The minimum number of edges per node to test.
    """
    cys_file = data_path / "cytoscape" / "michaelis_2023.cys"
    network = risk_obj.load_network_cytoscape(
        filepath=str(cys_file),
        source_label="source",
        target_label="target",
        min_edges_per_node=min_edges,
        compute_sphere=True,
        surface_depth=0.5,
    )

    # Check that each node has at least min_edges
    for node in network.nodes:
        assert network.degree[node] >= min_edges, f"Node {node} has fewer than {min_edges} edges"


def test_node_and_edge_attributes(risk_obj, data_path):
    """
    Test that nodes and edges have the required attributes after loading.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        data_path: The base path to the directory containing the Cytoscape file.
    """
    cys_file = data_path / "cytoscape" / "michaelis_2023.cys"
    network = risk_obj.load_network_cytoscape(
        filepath=str(cys_file),
        source_label="source",
        target_label="target",
    )

    # Validate node attributes
    for node, attrs in network.nodes(data=True):
        assert "x" in attrs, f"Node {node} is missing 'x' attribute"
        assert "y" in attrs, f"Node {node} is missing 'y' attribute"
        assert "label" in attrs, f"Node {node} is missing 'label' attribute"

    # Validate edge attributes
    for u, v, attrs in network.edges(data=True):
        assert "length" in attrs, f"Edge ({u}, {v}) is missing 'length' attribute"
        assert "weight" in attrs, f"Edge ({u}, {v}) is missing 'weight' attribute"


def test_sphere_unfolding(risk_obj, data_path):
    """
    Test that the sphere-to-plane unfolding correctly updates node coordinates.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        data_path: The base path to the directory containing the Cytoscape file.
    """
    cys_file = data_path / "cytoscape" / "michaelis_2023.cys"
    network = risk_obj.load_network_cytoscape(
        filepath=str(cys_file),
        source_label="source",
        target_label="target",
        compute_sphere=True,
        surface_depth=0.5,
    )

    # Ensure all nodes have 'x' and 'y' coordinates in [0, 1]
    for node, attrs in network.nodes(data=True):
        assert -1 <= attrs["x"] <= 1, f"Node {node} 'x' coordinate is out of bounds"
        assert -1 <= attrs["y"] <= 1, f"Node {node} 'y' coordinate is out of bounds"


@pytest.mark.parametrize(
    "compute_sphere,node_coords",
    [
        # Flat x-axis (all x identical): exercises safe normalization without sphere mapping.
        (False, {"a": (1.0, 0.0), "b": (1.0, 1.0), "c": (1.0, 2.0)}),
        # Flat y-axis (all y identical): exercises safe normalization with sphere mapping enabled.
        (True, {"a": (0.0, 2.0), "b": (1.0, 2.0), "c": (2.0, 2.0)}),
    ],
)
def test_flat_axis_coordinates_remain_finite_after_loading(risk_obj, compute_sphere, node_coords):
    """
    Ensure coordinate normalization is stable when x or y has zero range.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        compute_sphere: Whether to enable spherical coordinate processing.
        node_coords: Mapping of node ids to (x, y) coordinates.
    """
    network = nx.Graph()
    network.add_edges_from([("a", "b"), ("b", "c")])
    for node, (x_coord, y_coord) in node_coords.items():
        network.nodes[node]["x"] = x_coord
        network.nodes[node]["y"] = y_coord
        network.nodes[node]["label"] = node

    loaded = risk_obj.load_network_networkx(
        network=network,
        compute_sphere=compute_sphere,
        surface_depth=0.2,
        min_edges_per_node=0,
    )

    # Guard against NaN/Inf coordinate propagation from zero-range normalization.
    for node, attrs in loaded.nodes(data=True):
        assert np.isfinite(attrs["x"]), f"Node {node} has non-finite x coordinate"
        assert np.isfinite(attrs["y"]), f"Node {node} has non-finite y coordinate"

    # Edge lengths must remain finite and strictly positive for downstream clustering/layout.
    for u, v, attrs in loaded.edges(data=True):
        assert np.isfinite(attrs["length"]), f"Edge ({u}, {v}) has non-finite length"
        assert attrs["length"] > 0, f"Edge ({u}, {v}) has non-positive length"


def test_edge_attribute_fallback(risk_obj, dummy_network):
    """
    Test fallback when edges are missing 'length' or 'weight' attributes.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        dummy_network: The network used to validate edge attribute fallback behavior.
    """
    # Remove 'length' and 'weight' attributes
    for u, v in dummy_network.edges():
        del dummy_network.edges[u, v]["length"]
        del dummy_network.edges[u, v]["weight"]

    network = risk_obj.load_network_networkx(network=dummy_network)

    # Ensure fallback attributes are assigned correctly
    for u, v, attrs in network.edges(data=True):
        assert "length" in attrs, f"Edge ({u}, {v}) is missing fallback 'length' attribute"
        assert "weight" in attrs, f"Edge ({u}, {v}) is missing fallback 'weight' attribute"


@pytest.mark.skipif(
    sys.platform == "win32" and sys.version_info[:2] == (3, 10),
    reason="Fails due to recursion depth in Windows 3.10",
)
def test_deterministic_network_loading(risk_obj, data_path):
    """
    Test that loading the same network produces identical results.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        data_path: The base path to the directory containing the Cytoscape file.
    """
    cys_file = data_path / "cytoscape" / "michaelis_2023.cys"
    network_1 = risk_obj.load_network_cytoscape(
        filepath=str(cys_file),
        source_label="source",
        target_label="target",
        compute_sphere=True,
        surface_depth=0.5,
    )
    network_2 = risk_obj.load_network_cytoscape(
        filepath=str(cys_file),
        source_label="source",
        target_label="target",
        compute_sphere=True,
        surface_depth=0.5,
    )

    assert nx.is_isomorphic(network_1, network_2), "Loaded networks should be identical"


def test_missing_node_attributes(risk_obj, cytoscape_network):
    """
    Test fallback mechanism for missing node attributes.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        cytoscape_network: The Cytoscape network to be loaded into the RISK network.
    """
    # Remove 'x', 'y', and 'label' attributes
    for node in cytoscape_network.nodes:
        attrs = cytoscape_network.nodes[node]
        attrs.pop("x", None)
        attrs.pop("y", None)
        attrs.pop("label", None)

    # Expect a ValueError to be raised due to missing 'x', 'y', and 'pos' attributes
    with pytest.raises(
        ValueError, match="Node .* is missing 'x', 'y', and a valid 'pos' attribute."
    ):
        risk_obj.load_network_networkx(network=cytoscape_network)


def test_remove_isolates_does_not_raise(risk_obj, dummy_network):
    """
    Test that canonical k-core removal (via min_edges_per_node) handles isolated nodes without error.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        dummy_network: The NetworkX graph object to be loaded into the RISK network.
    """
    G = dummy_network.copy()
    G.add_node("iso")
    G.nodes["iso"]["x"] = 0.0
    G.nodes["iso"]["y"] = 0.0
    G.nodes["iso"]["label"] = "iso"
    # Remove nodes with fewer than min_edges_per_node=1
    loaded = risk_obj.load_network_networkx(
        network=G, compute_sphere=False, surface_depth=0.1, min_edges_per_node=1
    )
    assert "iso" not in loaded.nodes, "Isolated node 'iso' should have been removed without error"


def test_graph_properties_consistent_after_loading(risk_obj, dummy_network):
    """
    Test that key graph properties (number of nodes/edges, degree sequence) are preserved after loading.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        dummy_network: The NetworkX graph object to be loaded into the RISK network.
    """
    original_n = dummy_network.number_of_nodes()
    original_e = dummy_network.number_of_edges()
    original_deg = sorted([d for n, d in dummy_network.degree()])
    loaded = risk_obj.load_network_networkx(network=dummy_network)
    assert loaded.number_of_nodes() == original_n, "Node count changed after loading"
    assert loaded.number_of_edges() == original_e, "Edge count changed after loading"
    loaded_deg = sorted([d for n, d in loaded.degree()])
    assert loaded_deg == original_deg, "Degree sequence changed after loading"


def test_kcore_removal_and_connectivity(risk_obj, dummy_network):
    """
    Test that k-core removal via min_edges_per_node preserves connectivity if possible and removes nodes with < k degree.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        dummy_network: The NetworkX graph object to be loaded into the RISK network.
    """
    k = 2
    loaded = risk_obj.load_network_networkx(network=dummy_network, min_edges_per_node=k)
    # All nodes must have degree >= k
    for n in loaded.nodes:
        assert loaded.degree[n] >= k, f"Node {n} has degree < {k} after k-core removal"
    # If the original was connected, the result should be empty only if k-core is empty
    if nx.is_connected(dummy_network):
        kcore = nx.k_core(dummy_network, k)
        assert set(loaded.nodes) == set(
            kcore.nodes
        ), "Loaded k-core nodes do not match networkx k-core"


def test_edge_lengths_positive_and_symmetric(risk_obj, dummy_network, caplog):
    """
    Test that all edge 'length' attributes are positive and symmetric after loading
    an undirected network, and that edge-length issues (if any) are reported as a
    single consolidated warning.
    """
    caplog.clear()

    loaded = risk_obj.load_network_networkx(network=dummy_network)

    # Validate edge length properties
    for u, v, attrs in loaded.edges(data=True):
        assert attrs["length"] > 0, f"Edge ({u},{v}) has non-positive length"
        if loaded.has_edge(v, u):
            attrs2 = loaded.get_edge_data(v, u)
            assert np.isclose(
                attrs["length"], attrs2["length"]
            ), f"Edge lengths not symmetric for ({u},{v})"

    # Logging behavior: either silent or a single summary warning
    warnings = [rec for rec in caplog.records if rec.levelname == "WARNING"]
    assert len(warnings) <= 1, "Expected at most one consolidated warning for edge lengths"


def test_node_coordinates_within_unit_bounds(risk_obj, data_path):
    """
    Test that all node coordinates are within [0, 1] after loading (for normalized layouts).

    Args:
        risk_obj: The RISK object instance used for loading the network.
        data_path: The base path to the directory containing the Cytoscape file.
    """
    cys_file = data_path / "cytoscape" / "michaelis_2023.cys"
    net = risk_obj.load_network_cytoscape(
        filepath=str(cys_file),
        source_label="source",
        target_label="target",
        compute_sphere=False,
    )
    for n, attrs in net.nodes(data=True):
        assert 0.0 <= attrs["x"] <= 1.0, f"Node {n} x={attrs['x']} not in [0,1]"
        assert 0.0 <= attrs["y"] <= 1.0, f"Node {n} y={attrs['y']} not in [0,1]"


def test_deterministic_node_coordinates(risk_obj, data_path):
    """
    Test that node coordinates are deterministic: loading the same file twice yields same coordinates.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        data_path: The base path to the directory containing the Cytoscape file.
    """
    cys_file = data_path / "cytoscape" / "michaelis_2023.cys"
    net1 = risk_obj.load_network_cytoscape(
        filepath=str(cys_file),
        source_label="source",
        target_label="target",
        compute_sphere=False,
    )
    net2 = risk_obj.load_network_cytoscape(
        filepath=str(cys_file),
        source_label="source",
        target_label="target",
        compute_sphere=False,
    )
    coords1 = [(attrs["x"], attrs["y"]) for n, attrs in sorted(net1.nodes(data=True))]
    coords2 = [(attrs["x"], attrs["y"]) for n, attrs in sorted(net2.nodes(data=True))]
    np.testing.assert_allclose(coords1, coords2, err_msg="Node coordinates are not deterministic")


def test_load_network_without_edges_raises(risk_obj):
    """
    Test that a network with no edges is refused with a clear message.

    Args:
        risk_obj: The RISK object instance used for loading the network.
    """
    network = nx.Graph()
    network.add_nodes_from([(0, {"x": 0.0, "y": 0.0}), (1, {"x": 1.0, "y": 1.0})])

    with pytest.raises(ValueError, match="no edges"):
        risk_obj.load_network_networkx(network=network)


def test_load_network_cytoscape_leaves_the_working_directory_alone(
    risk_obj, data_path, tmp_path, monkeypatch
):
    """
    Test that loading a Cytoscape file writes nothing to, and removes nothing from, the working directory.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        data_path: The base path to the directory containing the Cytoscape file.
        tmp_path: Temporary directory used as the working directory.
        monkeypatch: Pytest fixture for changing the working directory.
    """
    filepath = (data_path / "cytoscape" / "michaelis_2023.cys").resolve()
    existing = tmp_path / ".tmp_cytoscape"
    existing.mkdir()
    monkeypatch.chdir(tmp_path)

    risk_obj.load_network_cytoscape(
        filepath=str(filepath), source_label="source", target_label="target", view_name=""
    )

    assert list(tmp_path.iterdir()) == [existing]


def test_kcore_pruning_keeps_the_network_node_order(risk_obj):
    """
    Test that the nodes left after pruning keep their order, so that a seeded run repeats.

    Args:
        risk_obj: The RISK object instance used for loading the network.
    """
    network = nx.Graph()
    names = [f"gene{index}" for index in range(30)]
    network.add_nodes_from(
        (name, {"label": name, "x": i, "y": i % 3}) for i, name in enumerate(names)
    )
    # A ring of nine among thirty: pruning keeps under half, where k_core reorders nodes
    network.add_edges_from(zip(names[:9], names[1:9] + names[:1]))

    loaded = risk_obj.load_network_networkx(network=network, min_edges_per_node=2)

    assert [loaded.nodes[node]["label"] for node in loaded] == names[:9]


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_load_network_refuses_a_coordinate_that_is_not_finite(risk_obj, value):
    """
    Test that one bad coordinate is refused rather than flattening every edge length.

    Args:
        risk_obj: The RISK object instance used for loading the network.
        value (float): The coordinate that is not finite.
    """
    network = nx.Graph()
    network.add_node("A", label="A", x=value, y=0.0)
    network.add_node("B", label="B", x=1.0, y=1.0)
    network.add_edge("A", "B")

    with pytest.raises(ValueError, match="coordinates must be finite"):
        risk_obj.load_network_networkx(network=network)
