"""
risk/network/io
~~~~~~~~~~~~~~~
"""

import copy
import json
import os
import pickle
import shutil
import zipfile
from collections import defaultdict
from xml.dom import minidom

import networkx as nx
import numpy as np
import pandas as pd

from ..log import log_header, logger, params


class NetworkAPI:
    """
    Public-facing interface for loading and initializing network data.
    Delegates to the NetworkIO worker class for actual I/O and processing.
    """

    def load_network_gpickle(
        self,
        filepath: str,
        compute_sphere: bool = True,
        surface_depth: float = 0.0,
        min_edges_per_node: int = 0,
    ) -> nx.Graph:
        """
        Load a network from a GPickle file via NetworkIO.

        Args:
            filepath (str): Path to the GPickle file.
            compute_sphere (bool, optional): Override or use API default. Defaults to True.
            surface_depth (float, optional): Override or use API default. Defaults to 0.0.
            min_edges_per_node (int, optional): Override or use API default. Defaults to 0.

        Returns:
            nx.Graph: Loaded and processed network.
        """
        io = NetworkIO(
            compute_sphere=compute_sphere,
            surface_depth=surface_depth,
            min_edges_per_node=min_edges_per_node,
        )
        return io.load_network_gpickle(filepath=filepath)

    def load_network_networkx(
        self,
        network: nx.Graph,
        compute_sphere: bool = True,
        surface_depth: float = 0.0,
        min_edges_per_node: int = 0,
    ) -> nx.Graph:
        """
        Load a NetworkX graph via NetworkIO.

        Args:
            network (nx.Graph): A NetworkX graph object.
            compute_sphere (bool, optional): Override or use API default. Defaults to True.
            surface_depth (float, optional): Override or use API default. Defaults to 0.0.
            min_edges_per_node (int, optional): Override or use API default. Defaults to 0.

        Returns:
            nx.Graph: Processed network.
        """
        io = NetworkIO(
            compute_sphere=compute_sphere,
            surface_depth=surface_depth,
            min_edges_per_node=min_edges_per_node,
        )
        return io.load_network_networkx(network=network)

    def load_network_cytoscape(
        self,
        filepath: str,
        source_label: str = "source",
        target_label: str = "target",
        view_name: str = "",
        compute_sphere: bool = True,
        surface_depth: float = 0.0,
        min_edges_per_node: int = 0,
    ) -> nx.Graph:
        """
        Load a network from a Cytoscape file via NetworkIO.

        Args:
            filepath (str): Path to the Cytoscape file.
            source_label (str, optional): Source node label. Defaults to "source".
            target_label (str, optional): Target node label. Defaults to "target".
            view_name (str, optional): Specific view name to load. Defaults to "".
            compute_sphere (bool, optional): Override or use API default. Defaults to True.
            surface_depth (float, optional): Override or use API default. Defaults to 0.0.
            min_edges_per_node (int, optional): Override or use API default. Defaults to 0.

        Returns:
            nx.Graph: Loaded and processed network.
        """
        io = NetworkIO(
            compute_sphere=compute_sphere,
            surface_depth=surface_depth,
            min_edges_per_node=min_edges_per_node,
        )
        return io.load_network_cytoscape(
            filepath=filepath,
            source_label=source_label,
            target_label=target_label,
            view_name=view_name,
        )

    def load_network_cyjs(
        self,
        filepath: str,
        source_label: str = "source",
        target_label: str = "target",
        compute_sphere: bool = True,
        surface_depth: float = 0.0,
        min_edges_per_node: int = 0,
    ) -> nx.Graph:
        """
        Load a network from a Cytoscape JSON (.cyjs) file through `NetworkIO`.

        Args:
            filepath (str): Path to the Cytoscape JSON file.
            source_label (str, optional): Column storing source node ids. Defaults to "source".
            target_label (str, optional): Column storing target node ids. Defaults to "target".
            compute_sphere (bool, optional): Whether to project coordinates onto a sphere before
                flattening. Defaults to True.
            surface_depth (float, optional): Depth offset used during sphere projection. Defaults
                to 0.0.
            min_edges_per_node (int, optional): Minimum degree retained during k-core pruning.
                Defaults to 0.

        Returns:
            nx.Graph: Processed network with numeric node ids and normalized coordinates.
        """
        io = NetworkIO(
            compute_sphere=compute_sphere,
            surface_depth=surface_depth,
            min_edges_per_node=min_edges_per_node,
        )
        return io.load_network_cyjs(
            filepath=filepath,
            source_label=source_label,
            target_label=target_label,
        )


class NetworkIO:
    """
    A class for loading, processing, and managing network data.

    The NetworkIO class provides methods to load network data from various formats (e.g., GPickle,
    NetworkX) and process the network by adjusting node coordinates, calculating edge lengths, and
    validating graph structure.
    """

    def __init__(
        self,
        compute_sphere: bool = True,
        surface_depth: float = 0.0,
        min_edges_per_node: int = 0,
    ):
        """
        Initialize the NetworkIO class.

        Args:
            compute_sphere (bool, optional): Whether to map nodes to a sphere. Defaults to True.
            surface_depth (float, optional): Surface depth for the sphere. Defaults to 0.0.
            min_edges_per_node (int, optional): Minimum number of edges per node (k-core threshold). Defaults to 0.
        """
        self.compute_sphere = compute_sphere
        self.surface_depth = surface_depth
        self.min_edges_per_node = min_edges_per_node
        # Log the initialization of the NetworkIO class
        params.log_network(
            compute_sphere=compute_sphere,
            surface_depth=surface_depth,
            min_edges_per_node=min_edges_per_node,
        )

    def load_network_gpickle(self, filepath: str) -> nx.Graph:
        """
        Load a network from a GPickle file.

        Args:
            filepath (str): Path to the GPickle file.

        Returns:
            nx.Graph: Loaded and processed network.
        """
        filetype = "GPickle"
        # Log the loading of the GPickle file
        params.log_network(filetype=filetype, filepath=filepath)
        self._log_loading_network(filetype, filepath=filepath)

        with open(filepath, "rb") as f:
            G = pickle.load(f)

        # Initialize the graph
        return self._initialize_graph(G)

    def load_network_networkx(self, network: nx.Graph) -> nx.Graph:
        """
        Load a NetworkX graph.

        Args:
            network (nx.Graph): A NetworkX graph object.

        Returns:
            nx.Graph: Processed network.
        """
        filetype = "NetworkX"
        # Log the loading of the NetworkX graph
        params.log_network(filetype=filetype)
        self._log_loading_network(filetype)

        # Important: Make a copy of the network to avoid modifying the original
        network_copy = copy.deepcopy(network)
        # Initialize the graph
        return self._initialize_graph(network_copy)

    def load_network_cytoscape(
        self,
        filepath: str,
        source_label: str = "source",
        target_label: str = "target",
        view_name: str = "",
    ) -> nx.Graph:
        """
        Load a network from a Cytoscape file.

        Args:
            filepath (str): Path to the Cytoscape file.
            source_label (str, optional): Source node label. Defaults to "source".
            target_label (str, optional): Target node label. Defaults to "target".
            view_name (str, optional): Specific view name to load. Defaults to "".

        Returns:
            nx.Graph: Loaded and processed network.

        Raises:
            ValueError: If no matching attribute metadata file is found.
            KeyError: If the source or target label is not found in the attribute table.
        """
        filetype = "Cytoscape"
        # Log the loading of the Cytoscape file
        params.log_network(filetype=filetype, filepath=str(filepath))
        self._log_loading_network(filetype, filepath=filepath)

        cys_files = []
        tmp_dir = ".tmp_cytoscape"
        # Extract the Cytoscape bundle into a throwaway directory so intermediate files never linger.
        try:
            os.makedirs(tmp_dir, exist_ok=True)
            # Cytoscape bundles node layout and attribute tables together; unpack once for reuse below.
            with zipfile.ZipFile(filepath, "r") as zip_ref:
                cys_files = zip_ref.namelist()
                zip_ref.extractall(tmp_dir)

            # Reuse the first or requested view so downstream plots mirror Cytoscape's layout.
            cys_view_file = self._select_cytoscape_view_file(
                cys_files=cys_files,
                tmp_dir=tmp_dir,
                view_name=view_name,
            )
            view_positions = self._extract_view_positions(cys_view_file=cys_view_file)
            view_labels = set(view_positions)

            node_aliases = self._build_node_alias_map(
                cys_files=cys_files,
                tmp_dir=tmp_dir,
                view_labels=view_labels,
            )
            attribute_table = self._select_edge_table(
                cys_files=cys_files,
                tmp_dir=tmp_dir,
                source_label=source_label,
                target_label=target_label,
                node_aliases=node_aliases,
                view_labels=view_labels,
            )
            G, skipped_edges = self._build_graph_from_edge_table(
                attribute_table=attribute_table,
                source_label=source_label,
                target_label=target_label,
                node_aliases=node_aliases,
                view_labels=view_labels,
            )

            for node in G.nodes():
                G.nodes[node]["label"] = node
                G.nodes[node]["x"] = view_positions[node][0]
                G.nodes[node]["y"] = view_positions[node][1]

            if skipped_edges:
                total_rows = len(attribute_table)
                logger.warning(
                    "CYTOSCAPE EDGE FILTER WARNING — "
                    f"{skipped_edges} out of {total_rows} edges "
                    f"({skipped_edges / total_rows:.2%}) were skipped because their endpoints "
                    "were not present in the selected view."
                )

            return self._initialize_graph(G)

        finally:
            if os.path.exists(tmp_dir):
                shutil.rmtree(tmp_dir)

    def _select_cytoscape_view_file(
        self,
        cys_files: list,
        tmp_dir: str,
        view_name: str = "",
    ) -> str:
        """
        Select a Cytoscape view file from a session archive.

        Args:
            cys_files (list): List of extracted file paths from a .cys archive.
            tmp_dir (str): Temporary extraction directory.
            view_name (str, optional): Optional suffix of a specific view to load.

        Returns:
            str: Absolute path to the selected view file.

        Raises:
            ValueError: If no view files exist or a requested view is not found.
        """
        view_files = [os.path.join(tmp_dir, cf) for cf in cys_files if "/views/" in cf]
        if not view_files:
            raise ValueError("No Cytoscape view files were found in the session archive.")

        if not view_name:
            return view_files[0]

        matching = [vf for vf in view_files if vf.endswith(view_name + ".xgmml")]
        if not matching:
            raise ValueError(
                f"View '{view_name}' was not found. Available views: "
                f"{', '.join(os.path.basename(vf) for vf in view_files)}"
            )
        return matching[0]

    def _extract_view_positions(self, cys_view_file: str) -> dict:
        """
        Extract node positions from a Cytoscape view file keyed by node label.

        Args:
            cys_view_file (str): Path to a Cytoscape view XGMML file.

        Returns:
            dict: Mapping of node label -> (x, y) coordinates.
        """
        cys_view_dom = minidom.parse(cys_view_file)
        cys_nodes = cys_view_dom.getElementsByTagName("node")
        view_positions = {}

        for node in cys_nodes:
            node_id = str(node.attributes["label"].value)
            for child in node.childNodes:
                if child.nodeType == 1 and child.tagName == "graphics":
                    view_positions[node_id] = (
                        float(child.attributes["x"].value),
                        float(child.attributes["y"].value),
                    )
                    break

        return view_positions

    def _read_cytable(self, filepath: str) -> pd.DataFrame:
        """
        Read and normalize a Cytoscape .cytable file.

        Args:
            filepath (str): Path to a .cytable file.

        Returns:
            pd.DataFrame: Parsed attribute table without metadata preamble rows.
        """
        try:
            table = pd.read_csv(
                filepath,
                sep=",",
                header=None,
                skiprows=1,
                dtype=str,
                engine="c",
                low_memory=False,
            )
        except (pd.errors.ParserError, ValueError):
            try:
                table = pd.read_csv(
                    filepath,
                    sep=",",
                    header=None,
                    skiprows=1,
                    dtype=str,
                    engine="python",
                )
            except (pd.errors.ParserError, ValueError) as error:
                raise ValueError(f"Unable to parse Cytoscape table: {filepath}") from error

        if table.empty:
            return table

        table.columns = table.iloc[0]
        table = table.iloc[4:, :]
        table = table.dropna(how="all").reset_index(drop=True)
        return table

    def _build_node_alias_map(
        self,
        cys_files: list,
        tmp_dir: str,
        view_labels: set,
    ) -> dict:
        """
        Build a robust lookup of alternate Cytoscape node identifiers to view labels.

        Args:
            cys_files (list): List of extracted file paths from a .cys archive.
            tmp_dir (str): Temporary extraction directory.
            view_labels (set): Node labels present in the selected view.

        Returns:
            dict: Alias map for resolving edge endpoints to view node labels.
        """
        aliases = {label: label for label in view_labels}
        key_columns = ["SUID", "id", "id_original", "shared name", "shared_name", "name", "symbol"]
        label_columns = ["shared name", "shared_name", "name", "label"]
        node_tables = [
            os.path.join(tmp_dir, cf)
            for cf in cys_files
            if "/tables/" in cf and "CyNode" in cf and cf.endswith("node.cytable")
        ]
        # Parse each node table and harvest identifier aliases that map to labels in the active view.
        for node_table in node_tables:
            try:
                table = self._read_cytable(node_table)
            except ValueError:
                continue
            if table.empty:
                continue

            # Pick the first available label-like column to serve as the canonical alias target.
            available_label_columns = [col for col in label_columns if col in table.columns]
            if not available_label_columns:
                continue

            label_col = available_label_columns[0]
            for _, row in table.iterrows():
                row_label = row.get(label_col)
                if not isinstance(row_label, str) or row_label not in view_labels:
                    continue

                for key_col in key_columns:
                    key = row.get(key_col)
                    if isinstance(key, str) and key:
                        aliases[key] = row_label

        return aliases

    def _select_edge_table(
        self,
        cys_files: list,
        tmp_dir: str,
        source_label: str,
        target_label: str,
        node_aliases: dict,
        view_labels: set,
    ) -> pd.DataFrame:
        """
        Select the edge table that best matches the current view after alias resolution.

        Args:
            cys_files (list): List of extracted file paths from a .cys archive.
            tmp_dir (str): Temporary extraction directory.
            source_label (str): Source column name.
            target_label (str): Target column name.
            node_aliases (dict): Alternate identifier map to view labels.
            view_labels (set): Node labels present in the selected view.

        Returns:
            pd.DataFrame: Best matching edge table.

        Raises:
            ValueError: If no edge table exists in the archive.
            KeyError: If no edge table contains the required source/target columns.
        """
        edge_table_paths = [
            os.path.join(tmp_dir, cf)
            for cf in cys_files
            if "/tables/" in cf and "edge.cytable" in cf and "SHARED_ATTRS" in cf
        ]
        # Validation
        if not edge_table_paths:
            raise ValueError("No matching edge metadata table was found.")

        # Track the edge table with the strongest endpoint overlap after alias resolution.
        best_table = None
        best_score = -1
        available_columns = defaultdict(int)
        for edge_table_path in edge_table_paths:
            try:
                edge_table = self._read_cytable(edge_table_path)
            except ValueError:
                continue
            for column in edge_table.columns:
                available_columns[column] += 1

            if source_label not in edge_table.columns or target_label not in edge_table.columns:
                continue

            # Score this table by counting edges whose resolved endpoints both land in the view.
            endpoints = edge_table[[source_label, target_label]].dropna().reset_index(drop=True)
            score = 0
            for _, row in endpoints.iterrows():
                source = node_aliases.get(str(row[source_label]), str(row[source_label]))
                target = node_aliases.get(str(row[target_label]), str(row[target_label]))
                if source in view_labels and target in view_labels:
                    score += 1

            if score > best_score:
                best_table = endpoints
                best_score = score

        # Validation
        if best_table is None:
            available = ", ".join(sorted(available_columns))
            raise KeyError(
                f"The column(s) '{source_label}, {target_label}' do not exist in edge tables. "
                f"Available columns are: {available}."
            )

        return best_table

    def _build_graph_from_edge_table(
        self,
        attribute_table: pd.DataFrame,
        source_label: str,
        target_label: str,
        node_aliases: dict,
        view_labels: set,
    ) -> tuple:
        """
        Build a graph from an edge table after resolving endpoint aliases.

        Args:
            attribute_table (pd.DataFrame): Edge table with source/target columns.
            source_label (str): Source column name.
            target_label (str): Target column name.
            node_aliases (dict): Alternate identifier map to view labels.
            view_labels (set): Node labels present in the selected view.

        Returns:
            tuple: (graph, skipped_edge_count)
        """
        G = nx.Graph()
        skipped_edges = 0

        # Resolve endpoint aliases and skip edges that reference nodes outside the selected view.
        for _, row in attribute_table.iterrows():
            source = node_aliases.get(str(row[source_label]), str(row[source_label]))
            target = node_aliases.get(str(row[target_label]), str(row[target_label]))
            if source not in view_labels or target not in view_labels:
                skipped_edges += 1
                continue
            G.add_edge(source, target)

        # Validation
        if G.number_of_edges() == 0:
            raise ValueError(
                "No valid edges could be resolved for the selected view. "
                "Try a different view or verify Cytoscape table mappings."
            )

        return G, skipped_edges

    def load_network_cyjs(
        self,
        filepath: str,
        source_label: str = "source",
        target_label: str = "target",
    ) -> nx.Graph:
        """
        Load and normalize a Cytoscape JSON (.cyjs) network.

        Args:
            filepath (str): Path to the Cytoscape JSON file.
            source_label (str, optional): Column storing source node ids. Defaults to "source".
            target_label (str, optional): Column storing target node ids. Defaults to "target".

        Returns:
            nx.Graph: Graph with labels, coordinates, and weights prepared for downstream use.
        """
        filetype = "Cytoscape JSON"
        # Log the loading of the Cytoscape JSON file
        params.log_network(filetype=filetype, filepath=str(filepath))
        self._log_loading_network(filetype, filepath=filepath)

        # Load the Cytoscape JSON file
        with open(filepath, "r", encoding="utf-8") as f:
            cyjs_data = json.load(f)

        G = nx.Graph()
        node_x_positions = {}
        node_y_positions = {}
        # Cytoscape JSON stores positions under the view "position" block.
        for node in cyjs_data["elements"]["nodes"]:
            node_data = node["data"]
            node_id = node_data.get("id_original", node_data.get("id"))
            node_x_positions[node_id] = node["position"]["x"]
            node_y_positions[node_id] = node["position"]["y"]

        # Edges reference original IDs; keep fallbacks so legacy exports still load.
        for edge in cyjs_data["elements"]["edges"]:
            edge_data = edge["data"]
            source = edge_data.get(f"{source_label}_original", edge_data.get(source_label))
            target = edge_data.get(f"{target_label}_original", edge_data.get(target_label))
            G.add_edge(source, target)

            if source not in G:
                G.add_node(source)
            if target not in G:
                G.add_node(target)

        for node in G.nodes():
            G.nodes[node]["label"] = node
            G.nodes[node]["x"] = node_x_positions.get(node, 0)
            G.nodes[node]["y"] = node_y_positions.get(node, 0)

        return self._initialize_graph(G)

    def _initialize_graph(self, G: nx.Graph) -> nx.Graph:
        """
        Initialize the graph by processing and validating its nodes and edges.

        Args:
            G (nx.Graph): The input NetworkX graph.

        Returns:
            nx.Graph: The processed and validated graph.
        """
        if G.number_of_edges() == 0:
            raise ValueError("The network has no edges.")
        self._validate_nodes(G)
        self._assign_edge_weights(G)
        self._assign_edge_lengths(G)
        self._remove_invalid_graph_properties(G)
        # IMPORTANT: This is where the graph node labels are converted to integers
        # Make sure to perform this step after all other processing
        G = nx.convert_node_labels_to_integers(G)
        return G

    def _remove_invalid_graph_properties(self, G: nx.Graph) -> None:
        """
        Remove invalid properties from the graph, including self-loops, nodes with fewer edges than
        the threshold, and isolated nodes.

        Args:
            G (nx.Graph): A NetworkX graph object.
        """
        # Count the number of nodes and edges before cleaning
        num_initial_nodes = G.number_of_nodes()
        num_initial_edges = G.number_of_edges()
        # Remove self-loops to ensure correct edge count
        G.remove_edges_from(nx.selfloop_edges(G))
        # Apply canonical node k-core pruning if requested
        if self.min_edges_per_node > 0:
            # networkx.k_core returns a subgraph; to preserve in-place behavior, copy back
            core = nx.k_core(G, k=self.min_edges_per_node)
            # Rebuild G in-place to keep external references valid
            G.clear()
            G.add_nodes_from(core.nodes(data=True))
            G.add_edges_from(core.edges(data=True))
            if G.number_of_edges() == 0:
                raise ValueError(
                    f"No edges are left with min_edges_per_node={self.min_edges_per_node}. Lower it."
                )

        # Log the number of nodes and edges before and after cleaning
        num_final_nodes = G.number_of_nodes()
        num_final_edges = G.number_of_edges()
        logger.debug(f"Initial node count: {num_initial_nodes}")
        logger.debug(f"Final node count: {num_final_nodes}")
        logger.debug(f"Initial edge count: {num_initial_edges}")
        logger.debug(f"Final edge count: {num_final_edges}")

    def _assign_edge_weights(self, G: nx.Graph) -> None:
        """
        Assign default edge weights to the graph.

        Args:
            G (nx.Graph): A NetworkX graph object.
        """
        # Set default weight for all edges in bulk
        default_weight = 1
        nx.set_edge_attributes(G, default_weight, "weight")

    def _validate_nodes(self, G: nx.Graph) -> None:
        """
        Validate the graph structure and attributes with attribute fallback for positions and labels.

        Args:
            G (nx.Graph): A NetworkX graph object.

        Raises:
            ValueError: If a node is missing 'x', 'y', and a valid 'pos' attribute.
        """
        # Retrieve all relevant attributes in bulk
        pos_attrs = nx.get_node_attributes(G, "pos")
        name_attrs = nx.get_node_attributes(G, "name")
        id_attrs = nx.get_node_attributes(G, "id")
        # Dictionaries to hold missing or fallback attributes
        x_attrs = {}
        y_attrs = {}
        label_attrs = {}
        nodes_with_missing_labels = []

        # Iterate through nodes to validate and assign missing attributes
        for node in G.nodes:
            attrs = G.nodes[node]
            # Validate and assign 'x' and 'y' attributes
            if "x" not in attrs or "y" not in attrs:
                if (
                    node in pos_attrs
                    and isinstance(pos_attrs[node], (list, tuple, np.ndarray))
                    and len(pos_attrs[node]) >= 2
                ):
                    x_attrs[node], y_attrs[node] = pos_attrs[node][:2]
                else:
                    raise ValueError(
                        f"Node {node} is missing 'x', 'y', and a valid 'pos' attribute."
                    )

            # Validate and assign 'label' attribute
            if "label" not in attrs:
                if node in name_attrs:
                    label_attrs[node] = name_attrs[node]
                elif node in id_attrs:
                    label_attrs[node] = id_attrs[node]
                else:
                    # Assign node ID as label and log the missing label
                    label_attrs[node] = str(node)
                    nodes_with_missing_labels.append(node)

        # Batch update attributes in the graph
        nx.set_node_attributes(G, x_attrs, "x")
        nx.set_node_attributes(G, y_attrs, "y")
        nx.set_node_attributes(G, label_attrs, "label")

        # Log a warning if any labels were missing
        if nodes_with_missing_labels:
            total_nodes = G.number_of_nodes()
            fraction_missing_labels = len(nodes_with_missing_labels) / total_nodes
            logger.warning(
                f"{len(nodes_with_missing_labels)} out of {total_nodes} nodes "
                f"({fraction_missing_labels:.2%}) were missing 'label' attributes and were assigned node IDs."
            )

    def _assign_edge_lengths(self, G: nx.Graph) -> None:
        """
        Prepare the network by adjusting surface depth and calculating edge lengths.

        Args:
            G (nx.Graph): The input network graph.
        """
        G_transformed = self._prepare_graph_for_edge_length_assignment(
            G,
            compute_sphere=self.compute_sphere,
            surface_depth=self.surface_depth,
        )
        self._calculate_and_set_edge_lengths(G_transformed, self.compute_sphere)

    def _prepare_graph_for_edge_length_assignment(
        self,
        G: nx.Graph,
        compute_sphere: bool = True,
        surface_depth: float = 0.0,
    ) -> nx.Graph:
        """
        Prepare the graph by normalizing coordinates and optionally mapping nodes to a sphere.

        Args:
            G (nx.Graph): The input graph.
            compute_sphere (bool): Whether to map nodes to a sphere. Defaults to True.
            surface_depth (float): The surface depth for mapping to a sphere. Defaults to 0.0.

        Returns:
            nx.Graph: The graph with transformed coordinates.
        """
        self._normalize_graph_coordinates(G)

        if compute_sphere:
            self._map_to_sphere(G)
            G_depth = self._create_depth(G, surface_depth=surface_depth)
        else:
            G_depth = G

        return G_depth

    def _calculate_and_set_edge_lengths(self, G: nx.Graph, compute_sphere: bool) -> None:
        """
        Compute and assign edge lengths in the graph.

        Args:
            G (nx.Graph): The input graph.
            compute_sphere (bool): Whether to compute spherical distances.
        """

        def compute_distance_vectorized(coords: np.ndarray, is_sphere: bool) -> np.ndarray:
            """
            Compute Euclidean or spherical distances between edges in bulk.

            Args:
                coords (np.ndarray): Array of shape (num_edges, 2, num_dimensions) containing coordinates.
                is_sphere (bool): Whether to compute spherical distances.

            Returns:
                np.ndarray: Array of distances for each edge.
            """
            u_coords, v_coords = coords[:, 0, :], coords[:, 1, :]
            if is_sphere:
                u_coords /= np.linalg.norm(u_coords, axis=1, keepdims=True)
                v_coords /= np.linalg.norm(v_coords, axis=1, keepdims=True)
                dot_products = np.einsum("ij,ij->i", u_coords, v_coords)
                return np.arccos(np.clip(dot_products, -1.0, 1.0))
            return np.linalg.norm(u_coords - v_coords, axis=1)

        # Precompute edge coordinate arrays and compute distances in bulk
        edge_data = np.array(
            [
                [
                    np.array([G.nodes[u]["x"], G.nodes[u]["y"], G.nodes[u].get("z", 0)]),
                    np.array([G.nodes[v]["x"], G.nodes[v]["y"], G.nodes[v].get("z", 0)]),
                ]
                for u, v in G.edges
            ]
        )
        # Compute distances
        distances = compute_distance_vectorized(edge_data, compute_sphere)
        # Assign Euclidean or spherical distances to edges
        n_invalid = 0
        for (u, v), distance in zip(G.edges, distances):
            if not np.isfinite(distance) or distance <= 0:
                n_invalid += 1
                distance = 1e-12
            G.edges[u, v]["length"] = distance

        # Log a warning if any invalid lengths were found
        if n_invalid > 0:
            total_edges = G.number_of_edges()
            logger.warning(
                "EDGE LENGTH WARNING — "
                f"{n_invalid} out of {total_edges} edges "
                f"({n_invalid / total_edges:.2%}) had invalid or non-positive lengths "
                "and were replaced with a minimal fallback value (1e-12)."
            )

    def _map_to_sphere(self, G: nx.Graph) -> None:
        """
        Map the x and y coordinates of graph nodes onto a 3D sphere.

        Args:
            G (nx.Graph): The input graph with nodes having 'x' and 'y' coordinates.
        """
        # Extract x, y coordinates as a NumPy array
        nodes = list(G.nodes)
        xy_coords = np.array([[G.nodes[node]["x"], G.nodes[node]["y"]] for node in nodes])
        # Normalize coordinates between [0, 1] with zero-range safeguards.
        normalized_xy = self._safe_min_max_normalize(xy_coords)
        # Convert normalized coordinates to spherical coordinates
        theta = normalized_xy[:, 0] * np.pi * 2
        phi = normalized_xy[:, 1] * np.pi
        # Compute 3D Cartesian coordinates
        x = np.sin(phi) * np.cos(theta)
        y = np.sin(phi) * np.sin(theta)
        z = np.cos(phi)
        # Assign coordinates back to graph nodes in bulk
        xyz_coords = {node: {"x": x[i], "y": y[i], "z": z[i]} for i, node in enumerate(nodes)}
        nx.set_node_attributes(G, xyz_coords)

    def _normalize_graph_coordinates(self, G: nx.Graph) -> None:
        """
        Normalize the x and y coordinates of the nodes in the graph to the [0, 1] range.

        Args:
            G (nx.Graph): The input graph with nodes having 'x' and 'y' coordinates.
        """
        # Extract x, y coordinates from the graph nodes
        xy_coords = np.array([[G.nodes[node]["x"], G.nodes[node]["y"]] for node in G.nodes()])
        # Normalize coordinates to [0, 1] with zero-range safeguards.
        normalized_xy = self._safe_min_max_normalize(xy_coords)
        # Update the node coordinates with the normalized values
        for i, node in enumerate(G.nodes()):
            G.nodes[node]["x"], G.nodes[node]["y"] = normalized_xy[i]

    def _safe_min_max_normalize(
        self, xy_coords: np.ndarray, zero_range_fill: float = 0.5
    ) -> np.ndarray:
        """
        Normalize 2D coordinates to [0, 1] while avoiding divide-by-zero for flat axes.

        Args:
            xy_coords (np.ndarray): Coordinate array of shape (n_nodes, 2).
            zero_range_fill (float, optional): Fill value used when an axis has zero range.
                Defaults to 0.5 (center of the normalized interval).

        Returns:
            np.ndarray: Normalized coordinates with finite values.
        """
        if xy_coords.size == 0:
            return np.empty_like(xy_coords, dtype=float)

        min_vals = np.min(xy_coords, axis=0)
        max_vals = np.max(xy_coords, axis=0)
        ranges = max_vals - min_vals
        zero_range_mask = np.isclose(ranges, 0.0)
        safe_ranges = ranges.copy()
        safe_ranges[zero_range_mask] = 1.0

        normalized_xy = (xy_coords - min_vals) / safe_ranges
        if np.any(zero_range_mask):
            normalized_xy[:, zero_range_mask] = zero_range_fill

        return normalized_xy

    def _create_depth(self, G: nx.Graph, surface_depth: float = 0.0) -> nx.Graph:
        """
        Adjust the 'z' attribute of each node based on the subcluster strengths and normalized surface depth.

        Args:
            G (nx.Graph): The input graph.
            surface_depth (float): The maximum surface depth to apply for the strongest subcluster.

        Returns:
            nx.Graph: The graph with adjusted 'z' attribute for each node.
        """
        if surface_depth >= 1.0:
            surface_depth -= 1e-6  # Cap the surface depth to prevent a value of 1.0

        # Compute subclusters as connected components
        connected_components = list(nx.connected_components(G))
        subcluster_strengths = {}
        max_strength = 0
        # Precompute strengths and track the maximum strength
        for component in connected_components:
            size = len(component)
            max_strength = max(max_strength, size)
            for node in component:
                subcluster_strengths[node] = size

        # Avoid repeated lookups and computations by pre-fetching node data
        nodes = list(G.nodes(data=True))
        node_updates = {}
        for node, attrs in nodes:
            strength = subcluster_strengths[node]
            normalized_surface_depth = (strength / max_strength) * surface_depth
            x, y, z = attrs["x"], attrs["y"], attrs["z"]
            norm = np.sqrt(x**2 + y**2 + z**2)
            adjusted_z = z - (z / norm) * normalized_surface_depth
            node_updates[node] = {"z": adjusted_z}

        # Batch update node attributes
        nx.set_node_attributes(G, node_updates)

        return G

    def _log_loading_network(
        self,
        filetype: str,
        filepath: str = "",
    ) -> None:
        """
        Log the loading of the network with relevant parameters.

        Args:
            filetype (str): The type of the file being loaded (e.g., 'CSV', 'JSON').
            filepath (str, optional): The path to the file being loaded. Defaults to "".
        """
        log_header("Loading network")
        logger.debug(f"Filetype: {filetype}")
        if filepath:
            logger.debug(f"Filepath: {filepath}")
        logger.debug(f"Minimum edges per node: {self.min_edges_per_node}")
        logger.debug(f"Projection: {'Sphere' if self.compute_sphere else 'Plane'}")
        if self.compute_sphere:
            logger.debug(f"Surface depth: {self.surface_depth}")
