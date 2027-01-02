"""
risk/network/plotter/_labels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""

import re
from functools import reduce
from typing import Any, Dict, List, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ...log import params
from ..graph import Graph
from ._utils import (
    calculate_bounding_box,
    get_annotated_domain_colors,
    slide_labels_inward,
    to_rgba,
)

TERM_DELIMITER = "::::"  # String used to separate multiple domain terms when constructing composite domain labels
RING_TURNS = 24  # Starting angles tried for the label ring within one spacing between labels
FENCE_RANGES = (
    1.5  # Tukey's upper fence: interquartile ranges past the upper quartile mark an outlier node
)
NO_LIMIT = int(1e6)  # Stands for a line limit the caller left unset
LABEL_MARGIN = 0.4  # Room kept round a fitted label, as a share of one line of its text
MIN_NODES_FOR_FENCE = 4  # Fewer nodes have no quartiles worth fencing, so none is an outlier


class Labels:
    """Class to handle the annotation of network graphs with labels for different domains."""

    def __init__(self, graph: Graph, ax: plt.Axes):
        """
        Initialize the Labeler object with a network graph and matplotlib axes.

        Args:
            graph (Graph): Graph object containing the network data.
            ax (plt.Axes): Matplotlib axes object to plot the labels on.
        """
        self.graph = graph
        self.ax = ax

    def plot_labels(
        self,
        scale: float = 1.05,
        offset: float = 0.10,
        font: str = "DejaVu Sans",
        fontcase: Union[str, Dict[str, str], None] = None,
        fontsize: int = 10,
        fontcolor: Union[str, List, Tuple, np.ndarray] = "black",
        fontalpha: Union[float, None] = 1.0,
        arrow_linewidth: float = 1,
        arrow_style: str = "->",
        arrow_color: Union[str, List, Tuple, np.ndarray] = "black",
        arrow_alpha: Union[float, None] = 1.0,
        arrow_base_shrink: float = 0.0,
        arrow_tip_shrink: float = 0.0,
        max_labels: Union[int, None] = None,
        max_label_lines: Union[int, None] = None,
        min_label_lines: int = 1,
        max_chars_per_line: Union[int, None] = None,
        min_chars_per_line: int = 1,
        words_to_omit: Union[List, None] = None,
        overlay_ids: bool = False,
        ids_to_keep: Union[List, Tuple, np.ndarray, None] = None,
        ids_to_labels: Union[Dict[int, str], None] = None,
        label_mode: str = "compressed",
        placement: str = "ring",
    ) -> None:
        """
        Annotate the network graph with labels for different domains, positioned around the network for clarity.

        Args:
            scale (float, optional): Scale factor for positioning labels around the perimeter. Defaults to 1.05.
            offset (float, optional): Offset distance for labels from the perimeter. Defaults to 0.10.
            font (str, optional): Font name for the labels. Defaults to "DejaVu Sans".
            fontcase (str, Dict[str, str], or None, optional): Defines how to transform the case of words.
                - If a string (e.g., 'upper', 'lower', 'title'), applies the transformation to all words.
                - If a dictionary, maps specific cases ('lower', 'upper', 'title') to transformations (e.g., 'lower'='upper').
                - If None, no transformation is applied.
            fontsize (int, optional): Font size for the labels. Defaults to 10.
            fontcolor (str, List, Tuple, or np.ndarray, optional): Color of the label text. Can be a string or RGBA array.
                Defaults to "black".
            fontalpha (float, None, optional): Transparency level for the font color. If provided, it overrides any existing alpha
                values found in fontcolor. Defaults to 1.0.
            arrow_linewidth (float, optional): Line width of the arrows pointing to centroids. Defaults to 1.
            arrow_style (str, optional): Style of the arrows pointing to centroids. Defaults to "->".
            arrow_color (str, List, Tuple, or np.ndarray, optional): Color of the arrows. Defaults to "black".
            arrow_alpha (float, None, optional): Transparency level for the arrow color. If provided, it overrides any existing alpha
                values found in arrow_color. Defaults to 1.0.
            arrow_base_shrink (float, optional): Distance between the text and the base of the arrow. Defaults to 0.0.
            arrow_tip_shrink (float, optional): Distance between the arrow tip and the centroid. Defaults to 0.0.
            max_labels (int, optional): Maximum number of labels to plot. Defaults to None (no limit).
            min_label_lines (int, optional): Minimum number of lines in a label. Defaults to 1.
            max_label_lines (int, optional): Maximum number of lines in a label. Defaults to None (no limit).
            min_chars_per_line (int, optional): Minimum number of characters in a line to display. Defaults to 1.
            max_chars_per_line (int, optional): Maximum number of characters in a line to display. Defaults to None (no limit).
            words_to_omit (List, optional): List of words to omit from the labels. Defaults to None.
            overlay_ids (bool, optional): Whether to overlay domain IDs in the center of the centroids. Defaults to False.
            ids_to_keep (List, Tuple, np.ndarray, or None, optional): IDs of domains that must be labeled. To discover domain IDs,
                you can set `overlay_ids=True`. Defaults to None.
            ids_to_labels (Dict[int, str], optional): A dictionary mapping domain IDs to custom labels (strings). Labels are wrapped
                to respect `max_chars_per_line` and `max_label_lines`. To supply exact multi-line formatting, join lines with "::::"
                (e.g., "RNA splicing::::regulation"); strings containing "::::" are stored verbatim. Defaults to None.
            label_mode (str, optional): How domain labels are generated. Choose "compressed" for a weighted summary of the words
                across a domain's terms, or "top_term" for the domain's highest-scoring annotation term, kept verbatim. In "top_term"
                mode, `words_to_omit`, `min_chars_per_line`, and `min_label_lines` do not apply, as with `ids_to_labels`, which takes
                precedence in either mode. Defaults to "compressed".
            placement (str, optional): Where labels stand. "ring" places them on a ring around the network. "fitted" starts
                them on the ring, then slides each in toward its domain until it would touch a node or another label, which
                suits a small network or a subnetwork. Defaults to "ring".

        Raises:
            ValueError: If `placement` is not "ring" or "fitted".
            ValueError: If `label_mode` is not "compressed" or "top_term".
            ValueError: If the number of provided `ids_to_keep` exceeds `max_labels`.
        """
        # Log the plotting parameters
        params.log_plotter(
            label_perimeter_scale=scale,
            label_offset=offset,
            label_font=font,
            label_fontcase=fontcase,
            label_fontsize=fontsize,
            label_fontcolor=(
                "custom" if isinstance(fontcolor, np.ndarray) else fontcolor
            ),  # np.ndarray usually indicates custom colors
            label_fontalpha=fontalpha,
            label_arrow_linewidth=arrow_linewidth,
            label_arrow_style=arrow_style,
            label_arrow_color="custom" if isinstance(arrow_color, np.ndarray) else arrow_color,
            label_arrow_alpha=arrow_alpha,
            label_arrow_base_shrink=arrow_base_shrink,
            label_arrow_tip_shrink=arrow_tip_shrink,
            label_max_labels=max_labels,
            label_min_label_lines=min_label_lines,
            label_max_label_lines=max_label_lines,
            label_max_chars_per_line=max_chars_per_line,
            label_min_chars_per_line=min_chars_per_line,
            label_words_to_omit=words_to_omit,
            label_overlay_ids=overlay_ids,
            label_ids_to_keep=ids_to_keep,
            label_ids_to_labels=ids_to_labels,
            label_mode=label_mode,
            label_placement=placement,
        )

        # Validate placement before any label processing
        if placement not in ("ring", "fitted"):
            raise ValueError(
                f"Invalid placement '{placement}'. Allowed values are 'ring' or 'fitted'."
            )
        # Validate label_mode before any label processing
        if label_mode not in ("compressed", "top_term"):
            raise ValueError(
                f"Invalid label_mode '{label_mode}'. Allowed values are 'compressed' or 'top_term'."
            )

        # Convert ids_to_keep to a tuple if it is not None
        ids_to_keep = tuple(ids_to_keep) if ids_to_keep else tuple()
        # Set max_labels to the total number of domains if not provided (None)
        if max_labels is None:
            max_labels = len(self.graph.domain_id_to_displayed_node_ids_map)
        # Set max_label_lines and max_chars_per_line to large numbers if not provided (None)
        if max_label_lines is None:
            max_label_lines = NO_LIMIT
        if max_chars_per_line is None:
            max_chars_per_line = NO_LIMIT
        # Normalize words_to_omit to lowercase
        if words_to_omit:
            words_to_omit = list(set(word.lower() for word in words_to_omit))
        # Label each domain with its top term; explicit ids_to_labels entries take precedence
        if label_mode == "top_term":
            ids_to_labels = {**self._get_top_term_labels(), **(ids_to_labels or {})}

        # Calculate the center and radius of domains to position labels around the network
        domain_id_to_centroid_map = {}
        for domain_id, node_ids in self.graph.domain_id_to_displayed_node_ids_map.items():
            if node_ids:  # Skip if the domain has no nodes
                domain_id_to_centroid_map[domain_id] = self._calculate_domain_centroid(node_ids)

        # Initialize dictionaries and lists for valid indices
        valid_indices = []  # List of valid indices to plot colors and arrows
        filtered_domain_centroids = {}  # Filtered domain centroids to plot
        filtered_domain_terms = {}  # Filtered domain terms to plot
        # Handle the ids_to_keep logic
        if ids_to_keep:
            # Process the ids_to_keep first INPLACE
            self._process_ids_to_keep(
                domain_id_to_centroid_map=domain_id_to_centroid_map,
                ids_to_keep=ids_to_keep,
                ids_to_labels=ids_to_labels,
                words_to_omit=words_to_omit,
                max_labels=max_labels,
                min_label_lines=min_label_lines,
                max_label_lines=max_label_lines,
                min_chars_per_line=min_chars_per_line,
                max_chars_per_line=max_chars_per_line,
                filtered_domain_centroids=filtered_domain_centroids,
                filtered_domain_terms=filtered_domain_terms,
                valid_indices=valid_indices,
            )

        # Calculate remaining labels to plot after processing ids_to_keep
        remaining_labels = (
            max_labels - len(valid_indices) if valid_indices and max_labels else max_labels
        )
        # Process remaining domains INPLACE to fill in additional labels, if there are slots left
        if remaining_labels and remaining_labels > 0:
            self._process_remaining_domains(
                domain_id_to_centroid_map=domain_id_to_centroid_map,
                ids_to_keep=ids_to_keep,
                ids_to_labels=ids_to_labels,
                words_to_omit=words_to_omit,
                remaining_labels=remaining_labels,
                min_chars_per_line=min_chars_per_line,
                max_chars_per_line=max_chars_per_line,
                max_label_lines=max_label_lines,
                min_label_lines=min_label_lines,
                filtered_domain_centroids=filtered_domain_centroids,
                filtered_domain_terms=filtered_domain_terms,
                valid_indices=valid_indices,
            )

        # Calculate the bounding box around the network
        center, radius = calculate_bounding_box(self.graph.node_coordinates, radius_margin=scale)
        # Calculate the best positions for labels
        best_label_positions = self._calculate_best_label_positions(
            filtered_domain_centroids, center, radius, offset
        )
        # Split by special key TERM_DELIMITER into the lines each label is drawn in
        label_texts = {
            domain: self._format_label(filtered_domain_terms[domain], fontcase)
            for domain in best_label_positions
        }
        if placement == "fitted":
            best_label_positions = self._fit_label_positions(
                best_label_positions, label_texts, filtered_domain_centroids, font, fontsize
            )
        # Convert all domain colors to RGBA using the to_rgba helper function
        fontcolor_rgba = to_rgba(
            color=fontcolor,
            alpha=fontalpha,
            num_repeats=len(self.graph.domain_id_to_displayed_node_ids_map),
        )
        arrow_color_rgba = to_rgba(
            color=arrow_color,
            alpha=arrow_alpha,
            num_repeats=len(self.graph.domain_id_to_displayed_node_ids_map),
        )

        # Annotate the network with labels
        for idx, (domain, pos) in zip(valid_indices, best_label_positions.items()):
            target = self._calculate_label_target(
                self.graph.domain_id_to_displayed_node_ids_map[domain],
                filtered_domain_centroids[domain],
                pos,
            )
            self.ax.annotate(
                label_texts[domain],
                xy=target,
                xytext=pos,
                textcoords="data",
                ha="center",
                va="center",
                fontsize=fontsize,
                fontname=font,
                color=fontcolor_rgba[idx],
                arrowprops={
                    "arrowstyle": arrow_style,
                    "linewidth": arrow_linewidth,
                    "color": arrow_color_rgba[idx],
                    "alpha": arrow_alpha,
                    "shrinkA": arrow_base_shrink,
                    "shrinkB": arrow_tip_shrink,
                },
            )

        # Overlay domain ID at the centroid regardless of max_labels if requested
        if overlay_ids:
            for idx, domain in enumerate(self.graph.domain_id_to_displayed_node_ids_map):
                centroid = domain_id_to_centroid_map[domain]
                self.ax.text(
                    centroid[0],
                    centroid[1],
                    str(domain),
                    ha="center",
                    va="center",
                    fontsize=fontsize,
                    fontname=font,
                    color=fontcolor_rgba[idx],
                )

    def plot_sublabel(
        self,
        nodes: Union[List, Tuple, np.ndarray],
        label: str,
        radial_position: float = 0.0,
        scale: float = 1.05,
        offset: float = 0.10,
        font: str = "DejaVu Sans",
        fontsize: int = 10,
        fontcolor: Union[str, List, Tuple, np.ndarray] = "black",
        fontalpha: Union[float, None] = 1.0,
        arrow_linewidth: float = 1,
        arrow_style: str = "->",
        arrow_color: Union[str, List, Tuple, np.ndarray] = "black",
        arrow_alpha: Union[float, None] = 1.0,
        arrow_base_shrink: float = 0.0,
        arrow_tip_shrink: float = 0.0,
    ) -> None:
        """
        Annotate the network graph with a label for the given nodes, with one arrow pointing to each centroid of sublists of nodes.

        Args:
            nodes (List, Tuple, or np.ndarray): List of node labels or list of lists of node labels.
            label (str): The label to be annotated on the network.
            radial_position (float, optional): Radial angle for positioning the label, in degrees (0-360). Defaults to 0.0.
            scale (float, optional): Scale factor for positioning the label around the perimeter. Defaults to 1.05.
            offset (float, optional): Offset distance for the label from the perimeter. Defaults to 0.10.
            font (str, optional): Font name for the label. Defaults to "DejaVu Sans".
            fontsize (int, optional): Font size for the label. Defaults to 10.
            fontcolor (str, List, Tuple, or np.ndarray, optional): Color of the label text. Defaults to "black".
            fontalpha (float, None, optional): Transparency level for the font color. If provided, it overrides any existing alpha values found
                in fontcolor. Defaults to 1.0.
            arrow_linewidth (float, optional): Line width of the arrow pointing to the centroid. Defaults to 1.
            arrow_style (str, optional): Style of the arrows pointing to the centroid. Defaults to "->".
            arrow_color (str, List, Tuple, or np.ndarray, optional): Color of the arrow. Defaults to "black".
            arrow_alpha (float, None, optional): Transparency level for the arrow color. If provided, it overrides any existing alpha values
                found in arrow_color. Defaults to 1.0.
            arrow_base_shrink (float, optional): Distance between the text and the base of the arrow. Defaults to 0.0.
            arrow_tip_shrink (float, optional): Distance between the arrow tip and the centroid. Defaults to 0.0.

        Raises:
            ValueError: If no nodes are found in the network graph or if there are insufficient nodes to plot.
        """
        # Check if nodes is a list of lists or a flat list
        if any(isinstance(item, (list, tuple, np.ndarray)) for item in nodes):
            # If it's a list of lists, iterate over sublists
            node_groups = nodes
            # Convert fontcolor and arrow_color to RGBA arrays to match the number of groups
            fontcolor_rgba = to_rgba(color=fontcolor, alpha=fontalpha, num_repeats=len(node_groups))
            arrow_color_rgba = to_rgba(
                color=arrow_color, alpha=arrow_alpha, num_repeats=len(node_groups)
            )
        else:
            # If it's a flat list of nodes, treat it as a single group
            node_groups = [nodes]
            # Wrap the RGBA fontcolor and arrow_color in an array to index the first element
            fontcolor_rgba = np.array(to_rgba(color=fontcolor, alpha=fontalpha, num_repeats=1))
            arrow_color_rgba = np.array(
                to_rgba(color=arrow_color, alpha=arrow_alpha, num_repeats=1)
            )

        # Calculate the bounding box around the network
        center, radius = calculate_bounding_box(self.graph.node_coordinates, radius_margin=scale)
        # Convert radial position to radians, adjusting for a 90-degree rotation
        radial_radians = np.deg2rad(radial_position - 90)
        label_position = (
            center[0] + (radius + offset) * np.cos(radial_radians),
            center[1] + (radius + offset) * np.sin(radial_radians),
        )

        # Iterate over each group of nodes (either sublists or flat list)
        for idx, sublist in enumerate(node_groups):
            # Map node labels to IDs
            node_ids = [
                self.graph.node_label_to_node_id_map.get(node)
                for node in sublist
                if node in self.graph.node_label_to_node_id_map
            ]
            if not node_ids or len(node_ids) == 1:
                raise ValueError(
                    "No nodes found in the network graph or insufficient nodes to plot."
                )

            # Calculate the centroid of the provided nodes in this sublist
            centroid = self._calculate_domain_centroid(node_ids)
            # Annotate the network with the label and an arrow pointing to each centroid
            self.ax.annotate(
                label,
                xy=centroid,
                xytext=label_position,
                textcoords="data",
                ha="center",
                va="center",
                fontsize=fontsize,
                fontname=font,
                color=fontcolor_rgba[idx],
                arrowprops={
                    "arrowstyle": arrow_style,
                    "linewidth": arrow_linewidth,
                    "color": arrow_color_rgba[idx],
                    "alpha": arrow_alpha,
                    "shrinkA": arrow_base_shrink,
                    "shrinkB": arrow_tip_shrink,
                },
            )

    def _get_top_term_labels(self) -> Dict[int, str]:
        """
        Get each domain's highest-scoring annotation term, for use as its label.

        Returns:
            Dict[int, str]: A dictionary mapping domain IDs to their highest-scoring term.
        """
        # Full descriptions are already sorted by significance score in descending order
        return {
            domain_id: domain_info["full_descriptions"][0]
            for domain_id, domain_info in self.graph.domain_id_to_domain_info_map.items()
        }

    def _calculate_domain_centroid(self, nodes: List) -> tuple:
        """
        Calculate the most centrally located node in the domain based on the coordinates of the nodes.

        Args:
            nodes (List): List of node labels to include in the subnetwork.

        Returns:
            tuple: A tuple containing the domain's central node coordinates.
        """
        # Extract positions of all nodes in the domain
        node_positions = self.graph.node_coordinates[nodes, :]
        # Calculate the pairwise distance matrix between all nodes in the domain
        distances_matrix = np.linalg.norm(node_positions[:, np.newaxis] - node_positions, axis=2)
        # Sum the distances for each node to all other nodes in the domain
        sum_distances = np.sum(distances_matrix, axis=1)
        # Identify the node with the smallest total distance to others (the centroid)
        central_node_idx = np.argmin(sum_distances)
        # Map the domain to the coordinates of its central node
        domain_central_node = node_positions[central_node_idx]
        return domain_central_node

    def _format_label(self, domain_terms: str, fontcase: Union[str, Dict[str, str], None]) -> str:
        """
        Turn a domain's terms into the text of its label, one term per line.

        Args:
            domain_terms (str): The domain's terms joined by TERM_DELIMITER.
            fontcase (str, Dict[str, str], None): Case transformation applied to the words, as in `plot_labels`.

        Returns:
            str: The label's text.
        """
        terms = domain_terms.split(TERM_DELIMITER)
        if fontcase is not None:
            terms = self._apply_str_transformation(words=terms, transformation=fontcase)
        return "\n".join(terms)

    def _fit_label_positions(
        self,
        label_positions: Dict[int, np.ndarray],
        label_texts: Dict[int, str],
        domain_centroids: Dict[int, np.ndarray],
        font: str,
        fontsize: int,
    ) -> Dict[int, np.ndarray]:
        """
        Slide labels in from their ring places toward their domains, as far as they fit.

        Args:
            label_positions (Dict[int, np.ndarray]): Ring place of each label, by domain.
            label_texts (Dict[int, str]): Text of each label, by domain.
            domain_centroids (Dict[int, np.ndarray]): Central node of each labeled domain.
            font (str): Font of the label text.
            fontsize (int): Font size of the label text.

        Returns:
            Dict[int, np.ndarray]: Fitted place of each label, in the order of `label_positions`.
        """
        targets = {
            domain: self._calculate_label_target(
                self.graph.domain_id_to_displayed_node_ids_map[domain],
                domain_centroids[domain],
                position,
            )
            for domain, position in label_positions.items()
        }
        half_sizes = {
            domain: self._measure_label_half_size(text, font, fontsize)
            for domain, text in label_texts.items()
        }
        return slide_labels_inward(
            label_positions, targets, half_sizes, self.graph.node_coordinates
        )

    def _measure_label_half_size(self, text: str, font: str, fontsize: int) -> Tuple[float, float]:
        """
        Measure half the width and height of a label in data units, with the room kept round it.

        Args:
            text (str): Text of the label.
            font (str): Font of the label text.
            fontsize (int): Font size of the label text.

        Returns:
            Tuple[float, float]: Half width and half height, margin included.
        """
        artist = self.ax.text(0, 0, text, fontsize=fontsize, fontname=font)
        try:
            corners = self.ax.transData.inverted().transform(
                artist.get_window_extent().get_points()
            )
        finally:
            artist.remove()
        width, height = np.abs(corners[1] - corners[0])
        margin = LABEL_MARGIN * height / (text.count("\n") + 1)
        return width / 2 + margin, height / 2 + margin

    def _calculate_label_target(
        self, nodes: List, centroid: np.ndarray, label_position: Tuple[float, float]
    ) -> np.ndarray:
        """
        Find where a label's arrow ends: the domain's node nearest the label, skipping stray nodes.

        A node is stray when its distance from the domain's centroid lies beyond Tukey's upper fence,
        so the arrow meets the body of the domain rather than a node that stretches it. The centroid
        is itself a node of the domain and is never beyond the fence, so a target always exists.

        Args:
            nodes (List): Node indices of the domain.
            centroid (np.ndarray): The domain's central node coordinates.
            label_position (Tuple[float, float]): Where the label's text is placed.

        Returns:
            np.ndarray: Coordinates of the node the arrow points to.
        """
        positions = self.graph.node_coordinates[nodes, :]
        distances_from_centroid = np.linalg.norm(positions - centroid, axis=1)
        fence = np.inf
        if len(nodes) >= MIN_NODES_FOR_FENCE:
            lower, upper = np.percentile(distances_from_centroid, [25, 75])
            fence = upper + FENCE_RANGES * (upper - lower)
        body = positions[distances_from_centroid <= fence]
        return body[np.argmin(np.linalg.norm(body - np.asarray(label_position), axis=1))]

    def _process_ids_to_keep(
        self,
        domain_id_to_centroid_map: Dict[int, np.ndarray],
        ids_to_keep: Union[List[str], Tuple[str], np.ndarray],
        ids_to_labels: Union[Dict[int, str], None],
        words_to_omit: Union[List[str], None],
        max_labels: Union[int, None],
        min_label_lines: int,
        max_label_lines: int,
        min_chars_per_line: int,
        max_chars_per_line: int,
        filtered_domain_centroids: Dict[int, np.ndarray],
        filtered_domain_terms: Dict[int, str],
        valid_indices: List[int],
    ) -> None:
        """
        Process the ids_to_keep, apply filtering, and store valid domain centroids and terms.

        Args:
            domain_id_to_centroid_map (Dict[int, np.ndarray]): Mapping of domain IDs to their centroids.
            ids_to_keep (List, Tuple, or np.ndarray, optional): IDs of domains that must be labeled.
            ids_to_labels (Dict[int, str], None, optional): A dictionary mapping domain IDs to custom labels. Defaults to None.
            words_to_omit (List, optional): List of words to omit from the labels. Defaults to None.
            max_labels (int, optional): Maximum number of labels allowed.
            min_label_lines (int): Minimum number of lines in a label.
            max_label_lines (int): Maximum number of lines in a label.
            min_chars_per_line (int): Minimum number of characters in a line to display.
            max_chars_per_line (int): Maximum number of characters in a line to display.
            filtered_domain_centroids (Dict[int, np.ndarray]): Dictionary to store filtered domain centroids (output).
            filtered_domain_terms (Dict[str, str]): Dictionary to store filtered domain terms (output).
            valid_indices (List): List to store valid indices (output).

        Note:
            The `filtered_domain_centroids`, `filtered_domain_terms`, and `valid_indices` are modified in-place.

        Raises:
            ValueError: If the number of provided `ids_to_keep` exceeds `max_labels`.
        """
        # Check if the number of provided ids_to_keep exceeds max_labels
        if max_labels is not None and len(ids_to_keep) > max_labels:
            raise ValueError(
                f"Number of provided IDs ({len(ids_to_keep)}) exceeds max_labels ({max_labels})."
            )

        # Process each domain in ids_to_keep
        for domain_id in ids_to_keep:
            if (
                domain_id in self.graph.domain_id_to_domain_terms_map
                and domain_id in domain_id_to_centroid_map
            ):
                domain_centroid = domain_id_to_centroid_map[domain_id]
                # No need to filter the domain terms if it is in ids_to_keep
                _ = self._validate_and_update_domain(
                    domain_id=domain_id,
                    domain_centroid=domain_centroid,
                    domain_id_to_centroid_map=domain_id_to_centroid_map,
                    ids_to_labels=ids_to_labels,
                    words_to_omit=words_to_omit,
                    min_label_lines=min_label_lines,
                    max_label_lines=max_label_lines,
                    min_chars_per_line=min_chars_per_line,
                    max_chars_per_line=max_chars_per_line,
                    filtered_domain_centroids=filtered_domain_centroids,
                    filtered_domain_terms=filtered_domain_terms,
                    valid_indices=valid_indices,
                )

    def _process_remaining_domains(
        self,
        domain_id_to_centroid_map: Dict[int, np.ndarray],
        ids_to_keep: Union[List[str], Tuple[str], np.ndarray],
        ids_to_labels: Union[Dict[int, str], None],
        words_to_omit: Union[List[str], None],
        remaining_labels: int,
        min_label_lines: int,
        max_label_lines: int,
        min_chars_per_line: int,
        max_chars_per_line: int,
        filtered_domain_centroids: Dict[int, np.ndarray],
        filtered_domain_terms: Dict[int, str],
        valid_indices: List[int],
    ) -> None:
        """
        Process remaining domains to fill in additional labels, respecting the remaining_labels limit.

        Args:
            domain_id_to_centroid_map (Dict[int, np.ndarray]): Mapping of domain IDs to their centroids.
            ids_to_keep (List, Tuple, or np.ndarray, optional): IDs of domains that must be labeled.
            ids_to_labels (Dict[int, str], None, optional): A dictionary mapping domain IDs to custom labels. Defaults to None.
            words_to_omit (List, optional): List of words to omit from the labels. Defaults to None.
            remaining_labels (int): The remaining number of labels that can be generated.
            min_label_lines (int): Minimum number of lines in a label.
            max_label_lines (int): Maximum number of lines in a label.
            min_chars_per_line (int): Minimum number of characters in a line to display.
            max_chars_per_line (int): Maximum number of characters in a line to display.
            filtered_domain_centroids (Dict[int, np.ndarray]): Dictionary to store filtered domain centroids (output).
            filtered_domain_terms (Dict[str, str]): Dictionary to store filtered domain terms (output).
            valid_indices (List): List to store valid indices (output).

        Note:
            The `filtered_domain_centroids`, `filtered_domain_terms`, and `valid_indices` are modified in-place.
        """
        # Counter to track how many labels have been created
        label_count = 0
        # Collect domains not in ids_to_keep
        remaining_domains = {
            domain: centroid
            for domain, centroid in domain_id_to_centroid_map.items()
            if domain not in ids_to_keep and not pd.isna(domain)
        }

        # Function to calculate distance between two centroids
        def calculate_distance(centroid1, centroid2):
            return np.linalg.norm(centroid1 - centroid2)

        # Domains to plot on network
        selected_domain_ids = []
        # Find the farthest apart domains using centroids
        if remaining_domains and remaining_labels:
            first_domain = next(iter(remaining_domains))  # Pick the first domain to start
            selected_domain_ids.append(first_domain)

            while len(selected_domain_ids) < remaining_labels:
                farthest_domain = None
                max_distance = -1
                # Find the domain farthest from any already selected domain
                for candidate_domain, candidate_centroid in remaining_domains.items():
                    if candidate_domain in selected_domain_ids:
                        continue

                    # Calculate the minimum distance to any selected domain
                    min_distance = min(
                        calculate_distance(candidate_centroid, remaining_domains[dom])
                        for dom in selected_domain_ids
                    )
                    # Update the farthest domain if the minimum distance is greater
                    if min_distance > max_distance:
                        max_distance = min_distance
                        farthest_domain = candidate_domain

                # Add the farthest domain to the selected domains
                if farthest_domain:
                    selected_domain_ids.append(farthest_domain)
                else:
                    break  # No more domains to select

        # Process the selected domains and add to filtered lists
        for domain_id in selected_domain_ids:
            domain_centroid = remaining_domains[domain_id]
            is_domain_valid = self._validate_and_update_domain(
                domain_id=domain_id,
                domain_centroid=domain_centroid,
                domain_id_to_centroid_map=domain_id_to_centroid_map,
                ids_to_labels=ids_to_labels,
                words_to_omit=words_to_omit,
                min_label_lines=min_label_lines,
                max_label_lines=max_label_lines,
                min_chars_per_line=min_chars_per_line,
                max_chars_per_line=max_chars_per_line,
                filtered_domain_centroids=filtered_domain_centroids,
                filtered_domain_terms=filtered_domain_terms,
                valid_indices=valid_indices,
            )
            # Increment the label count if the domain is valid
            if is_domain_valid:
                label_count += 1
                if label_count >= remaining_labels:
                    break

    def _validate_and_update_domain(
        self,
        domain_id: int,
        domain_centroid: np.ndarray,
        domain_id_to_centroid_map: Dict[int, np.ndarray],
        ids_to_labels: Union[Dict[int, str], None],
        words_to_omit: Union[List[str], None],
        min_label_lines: int,
        max_label_lines: int,
        min_chars_per_line: int,
        max_chars_per_line: int,
        filtered_domain_centroids: Dict[int, np.ndarray],
        filtered_domain_terms: Dict[int, str],
        valid_indices: List[int],
    ) -> bool:
        """
        Validate and process the domain terms, updating relevant dictionaries if valid.

        Args:
            domain_id (int): Domain ID to process.
            domain_centroid (np.ndarray): Centroid position of the domain.
            domain_id_to_centroid_map (Dict[int, np.ndarray]): Mapping of domain IDs to their centroids.
            ids_to_labels (Dict[int, str], None, optional): A dictionary mapping domain IDs to custom labels. Defaults to None.
            words_to_omit (List[str], None, optional): List of words to omit from the labels. Defaults to None.
            min_label_lines (int): Minimum number of lines required in a label.
            max_label_lines (int): Maximum number of lines allowed in a label.
            min_chars_per_line (int): Minimum number of characters allowed per line.
            max_chars_per_line (int): Maximum number of characters allowed per line.
            filtered_domain_centroids (Dict[int, np.ndarray]): Dictionary to store valid domain centroids.
            filtered_domain_terms (Dict[str, str]): Dictionary to store valid domain terms.
            valid_indices (List[int]): List of valid domain indices.

        Returns:
            bool: True if the domain is valid and added to the filtered dictionaries, False otherwise.
        """
        if ids_to_labels and domain_id in ids_to_labels:
            raw_label = ids_to_labels[domain_id]
            if TERM_DELIMITER in raw_label:
                # Preserve explicit TERM_DELIMITER formatting supplied by the caller
                domain_terms = raw_label
            else:
                domain_terms = self._wrap_words(
                    raw_label.split(), max_chars_per_line, max_label_lines
                )
        else:
            # Process the domain terms automatically
            domain_terms = self._process_terms(
                domain_id=domain_id,
                words_to_omit=words_to_omit,
                max_label_lines=max_label_lines,
                min_chars_per_line=min_chars_per_line,
                max_chars_per_line=max_chars_per_line,
                min_label_lines=min_label_lines,
            )
            # If no valid terms are generated, skip further processing
            if not domain_terms:
                return False

            # Split the terms by TERM_DELIMITER and count the number of lines
            num_domain_lines = len(domain_terms.split(TERM_DELIMITER))
            # Check if the number of lines meets the minimum requirement
            if num_domain_lines < min_label_lines:
                return False

            # Skip auto-generated labels that duplicate an already-accepted label
            if domain_terms in filtered_domain_terms.values():
                return False

        # Store the valid terms and centroids
        filtered_domain_centroids[domain_id] = domain_centroid
        filtered_domain_terms[domain_id] = domain_terms
        valid_indices.append(list(domain_id_to_centroid_map.keys()).index(domain_id))

        return True

    def _process_terms(
        self,
        domain_id: int,
        words_to_omit: Union[List[str], None],
        max_label_lines: int,
        min_chars_per_line: int,
        max_chars_per_line: int,
        min_label_lines: int = 1,
    ) -> str:
        """
        Process terms for a domain, applying word length constraints and combining words where appropriate.

        Args:
            domain_id (int): Domain ID to process.
            words_to_omit (List[str], None): List of words to omit from the labels.
            max_label_lines (int): Maximum number of lines in a label.
            min_chars_per_line (int): Minimum number of characters in a line to display.
            max_chars_per_line (int): Maximum number of characters in a line to display.
            min_label_lines (int, optional): Fewest lines the label is balanced into. Defaults to 1.

        Returns:
            str: Processed terms separated by TERM_DELIMITER, with words combined if necessary to fit within constraints.
        """
        # Set custom labels from significant terms
        terms = self.graph.domain_id_to_domain_terms_map[domain_id].split(" ")
        # Apply words_to_omit and word length constraints
        terms = [
            term
            for term in terms
            if term.lower() not in (words_to_omit or []) and len(term) >= min_chars_per_line
        ]

        return self._wrap_words(terms, max_chars_per_line, max_label_lines, min_label_lines)

    def _wrap_words(
        self,
        words: List[str],
        max_chars_per_line: int,
        max_label_lines: int,
        min_label_lines: int = 1,
    ) -> str:
        """
        Choose the words that fit a label, then set them in even lines.

        Args:
            words (List[str]): List of words to wrap.
            max_chars_per_line (int): Maximum number of characters in a line to display.
            max_label_lines (int): Maximum number of lines in a label.
            min_label_lines (int, optional): Fewest lines the label is balanced into. Defaults to 1.

        Returns:
            str: The label's lines joined by TERM_DELIMITER.
        """
        combined = self._combine_words(words, max_chars_per_line, max_label_lines)
        # Without a line width there is nothing to balance against
        if max_chars_per_line >= NO_LIMIT:
            return combined

        lines = combined.split(TERM_DELIMITER)
        # Never balance below the fewest lines a label needs to be kept
        at_least = min(min_label_lines, len(lines))
        return TERM_DELIMITER.join(self._balance_lines(lines, max_chars_per_line, at_least))

    def _balance_lines(
        self, lines: List[str], max_chars_per_line: int, at_least: int = 1
    ) -> List[str]:
        """
        Set the words of `lines` again in the fewest lines that hold them, as even as they go (the
        least sum of squared line lengths, a tie ending on the shorter line), so that no short word
        is stranded on a line of its own. A word longer than a line keeps a line of its own.

        Args:
            lines (List[str]): Lines of a label, in order.
            max_chars_per_line (int): Maximum number of characters in a line to display.
            at_least (int, optional): Fewest lines to return, if there are words enough. Defaults to 1.

        Returns:
            List[str]: The same words in balanced lines.
        """

        def join(line: str, word: str) -> str:
            return f"{line}{word}" if line.endswith("-") else f"{line} {word}"

        text = reduce(join, lines)
        words = self._break_long_words(text.split(), max_chars_per_line)
        count = len(words)
        if count == 0:
            return []

        def cost(start: int, end: int) -> float:
            length = len(reduce(join, words[start:end]))
            fits = end - start == 1 or length <= max_chars_per_line
            return length**2 if fits else np.inf

        # best[i] is the cost of the words from i on, in as many lines as rounds run
        best = [cost(start, count) for start in range(count)]
        # breaks[k][i] is where the first of those lines ends
        breaks = [[count] * count]
        while len(breaks) < count and (len(breaks) < at_least or best[0] == np.inf):
            longer, ends = [np.inf] * count, [count] * count
            for start in range(count):
                for end in range(start + 1, count):
                    total = cost(start, end) + best[end]
                    if total <= longer[start]:
                        longer[start], ends[start] = total, end
            best = longer
            breaks.append(ends)

        balanced, start = [], 0
        for ends in reversed(breaks):
            if start == count:
                break
            balanced.append(reduce(join, words[start : ends[start]]))
            start = ends[start]
        return balanced

    def get_annotated_label_colors(
        self,
        cmap: str = "gist_rainbow",
        color: Union[str, List, Tuple, np.ndarray, None] = None,
        blend_colors: bool = False,
        blend_gamma: float = 2.2,
        min_scale: float = 0.8,
        max_scale: float = 1.0,
        scale_factor: float = 1.0,
        ids_to_colors: Union[Dict[int, Any], None] = None,
        random_seed: int = 888,
    ) -> List:
        """
        Get colors for the labels based on node annotation or a specified colormap.

        Args:
            cmap (str, optional): Name of the colormap to use for generating label colors. Defaults to "gist_rainbow".
            color (str, List, Tuple, np.ndarray, or None, optional): Color to use for the labels. Can be a single color or an array
                of colors. If None, the colormap will be used. Defaults to None.
            blend_colors (bool, optional): Whether to blend colors for nodes with multiple domains. Defaults to False.
            blend_gamma (float, optional): Gamma correction factor for perceptual color blending. Defaults to 2.2.
            min_scale (float, optional): Minimum intensity scale for the colors generated by the colormap.
                Controls the dimmest colors. Defaults to 0.8.
            max_scale (float, optional): Maximum intensity scale for the colors generated by the colormap.
                Controls the brightest colors. Defaults to 1.0.
            scale_factor (float, optional): Exponent for adjusting color scaling based on significance scores.
                A higher value increases contrast by dimming lower scores more. Defaults to 1.0.
            ids_to_colors (Dict[int, Any], None, optional): Mapping of domain IDs to specific colors. Defaults to None.
            random_seed (int, optional): Seed for random number generation to ensure reproducibility. Defaults to 888.

        Returns:
            List: Array of RGBA colors for label annotation.
        """
        return get_annotated_domain_colors(
            graph=self.graph,
            cmap=cmap,
            color=color,
            blend_colors=blend_colors,
            blend_gamma=blend_gamma,
            min_scale=min_scale,
            max_scale=max_scale,
            scale_factor=scale_factor,
            ids_to_colors=ids_to_colors,
            random_seed=random_seed,
        )

    def _break_long_words(self, words: List[str], max_chars_per_line: int) -> List[str]:
        """
        Break each word longer than a line after its hyphens into pieces that fit, so that a long
        hyphenated word is kept rather than dropped.

        Args:
            words (List[str]): List of words to break.
            max_chars_per_line (int): Maximum number of characters in a line to display.

        Returns:
            List[str]: The words, with each word too long for a line broken into pieces.
        """
        broken_words = []
        for word in words:
            # A word that fits, or has no hyphen to break at, is left as it is
            if len(word) <= max_chars_per_line or "-" not in word:
                broken_words.append(word)
                continue

            piece = ""
            for part in re.split(r"(?<=-)", word):
                if piece and len(piece) + len(part) > max_chars_per_line:
                    broken_words.append(piece)
                    piece = part
                else:
                    piece += part
            broken_words.append(piece)

        return broken_words

    def _combine_words(
        self, words: List[str], max_chars_per_line: int, max_label_lines: int
    ) -> str:
        """
        Combine words to fit within the max_chars_per_line and max_label_lines constraints, and separate the
        final output by TERM_DELIMITER for plotting.

        Args:
            words (List[str]): List of words to combine.
            max_chars_per_line (int): Maximum number of characters in a line to display.
            max_label_lines (int): Maximum number of lines in a label.

        Returns:
            str: String of combined words separated by ':' for line breaks.
        """

        def try_combinations(words_batch: List[str]) -> List[str]:
            """
            Try to combine words within a batch and return them with combined words separated by ':'.

            Args:
                words_batch (List[str]): List of words to combine.

            Returns:
                List[str]: List of combined words separated by ':'.
            """
            combined_lines = []
            i = 0
            while i < len(words_batch):
                current_word = words_batch[i]
                combined_word = current_word  # Start with the current word
                # Try to combine more words if possible, and ensure the combination fits within max_length
                for j in range(i + 1, len(words_batch)):
                    next_word = words_batch[j]
                    # Ensure that the combined word fits within the max_chars_per_line limit
                    if (
                        len(combined_word) + len(next_word) + 1 <= max_chars_per_line
                    ):  # +1 for space
                        combined_word = f"{combined_word} {next_word}"
                        i += 1  # Move past the combined word
                    else:
                        break  # Stop combining if the length is exceeded

                # Add the combined word only if it fits within the max_chars_per_line limit
                if len(combined_word) <= max_chars_per_line:
                    combined_lines.append(combined_word)  # Add the combined word
                # Move to the next word
                i += 1

                # Stop if we've reached the max_label_lines limit
                if len(combined_lines) >= max_label_lines:
                    break

            return combined_lines

        # Main logic: break words too long for a line, then start with max_label_lines number of words
        words = self._break_long_words(words, max_chars_per_line)
        combined_lines = try_combinations(words[:max_label_lines])
        remaining_words = words[max_label_lines:]  # Remaining words after the initial batch
        # Track words that have already been added
        existing_words = set(" ".join(combined_lines).split())

        # Continue pulling more words until we fill the lines
        while remaining_words and len(combined_lines) < max_label_lines:
            available_slots = max_label_lines - len(combined_lines)
            words_to_add = [
                word for word in remaining_words[:available_slots] if word not in existing_words
            ]
            remaining_words = remaining_words[available_slots:]
            # Update the existing words set
            existing_words.update(words_to_add)
            # Add to combined_lines only unique words
            combined_lines += try_combinations(words_to_add)

        # Words that are all longer than a line keep a line each, so that the domain keeps a label
        if not combined_lines:
            combined_lines = words
        # Join the final combined lines with TERM_DELIMITER, a special separator for line breaks
        return TERM_DELIMITER.join(combined_lines[:max_label_lines])

    def _calculate_best_label_positions(
        self,
        filtered_domain_centroids: Dict[int, Any],
        center: Tuple[float, float],
        radius: float,
        offset: float,
    ) -> Dict[int, Any]:
        """
        Calculate and optimize label positions for clarity.

        Args:
            filtered_domain_centroids (Dict[int, Any]): Centroids of the filtered domains.
            center (Tuple[float, float]): The center point around which labels are positioned.
            radius (float): The radius for positioning labels around the center.
            offset (float): The offset distance from the radius for positioning labels.

        Returns:
            Dict[int, Any]: Optimized positions for labels.
        """
        # Place nothing when no domain is labeled
        if not filtered_domain_centroids:
            return {}

        num_domains = len(filtered_domain_centroids)
        spacing = 2 * np.pi / num_domains
        best_label_positions: Dict[int, Any] = {}
        shortest_distance = np.inf
        # Turn the ring through one spacing, as the start of the equidistant positions is arbitrary
        for turn in range(RING_TURNS):
            # Calculate equidistant positions around the center for initial label placement
            equidistant_positions = self._calculate_equidistant_positions_around_center(
                center, radius, offset, num_domains, start_angle=turn * spacing / RING_TURNS
            )
            # Create a mapping of domains to their initial label positions
            label_positions = dict(zip(filtered_domain_centroids.keys(), equidistant_positions))
            # Optimize the label positions to minimize distance to domain centroids
            label_positions = self._optimize_label_positions(
                label_positions, filtered_domain_centroids
            )
            # Keep the turn that leaves the labels nearest their domains, the earliest on a tie
            total_distance = self._calculate_total_distance(
                label_positions, filtered_domain_centroids
            )
            if total_distance < shortest_distance:
                best_label_positions, shortest_distance = label_positions, total_distance
        return best_label_positions

    def _calculate_equidistant_positions_around_center(
        self,
        center: Tuple[float, float],
        radius: float,
        label_offset: float,
        num_domains: int,
        start_angle: float = 0.0,
    ) -> List[np.ndarray]:
        """
        Calculate positions around a center at equidistant angles.

        Args:
            center (Tuple[float, float]): The center point around which positions are calculated.
            radius (float): The radius at which positions are calculated.
            label_offset (float): The offset added to the radius for label positioning.
            num_domains (int): The number of positions (or domains) to calculate.
            start_angle (float, optional): The angle in radians of the first position. Defaults to 0.0.

        Returns:
            List[np.ndarray]: List of positions (as 2D numpy arrays) around the center.
        """
        # Calculate equidistant angles in radians around the center
        angles = start_angle + np.linspace(0, 2 * np.pi, num_domains, endpoint=False)
        # Compute the positions around the center using the angles
        return [
            center + (radius + label_offset) * np.array([np.cos(angle), np.sin(angle)])
            for angle in angles
        ]

    def _optimize_label_positions(
        self, best_label_positions: Dict[int, Any], domain_centroids: Dict[int, Any]
    ) -> Dict[int, Any]:
        """
        Optimize label positions around the perimeter to minimize total distance to centroids.

        Args:
            best_label_positions (Dict[int, Any]): Initial positions of labels around the perimeter.
            domain_centroids (Dict[int, Any]): Centroid positions of the domains.

        Returns:
            Dict[int, Any]: Optimized label positions.
        """
        # Each swap only changes two terms, so track the running total instead of recomputing it
        current_distance = self._calculate_total_distance(best_label_positions, domain_centroids)
        while True:
            improvement = False  # Start each iteration assuming no improvement
            # Iterate through each pair of labels to check for potential improvements
            for i in range(len(domain_centroids)):
                for j in range(i + 1, len(domain_centroids)):
                    # Evaluate the change in total distance from swapping two labels
                    swap_delta = self._swap_and_evaluate(
                        best_label_positions, i, j, domain_centroids
                    )
                    # If the swap improves the total distance, perform the swap
                    if swap_delta < 0:
                        labels = list(best_label_positions.keys())
                        best_label_positions[labels[i]], best_label_positions[labels[j]] = (
                            best_label_positions[labels[j]],
                            best_label_positions[labels[i]],
                        )
                        current_distance += swap_delta
                        improvement = True  # Found an improvement, so continue optimizing

            if not improvement:
                break  # Exit the loop if no improvement was found in this iteration

        return best_label_positions

    def _calculate_total_distance(
        self, label_positions: Dict[int, Any], domain_centroids: Dict[int, Any]
    ) -> float:
        """
        Calculate the total distance from label positions to their domain centroids.

        Args:
            label_positions (Dict[int, Any]): Positions of labels around the perimeter.
            domain_centroids (Dict[int, Any]): Centroid positions of the domains.

        Returns:
            float: The total distance from labels to centroids.
        """
        total_distance = 0.0
        # Iterate through each domain and calculate the distance to its centroid
        for domain, pos in label_positions.items():
            centroid = domain_centroids[domain]
            total_distance += float(np.linalg.norm(centroid - pos))

        return total_distance

    def _swap_and_evaluate(
        self,
        label_positions: Dict[int, Any],
        i: int,
        j: int,
        domain_centroids: Dict[int, Any],
    ) -> float:
        """
        Evaluate the change in total distance a swap would cause, without performing it.

        Args:
            label_positions (Dict[int, Any]): Positions of labels around the perimeter.
            i (int): Index of the first label to swap.
            j (int): Index of the second label to swap.
            domain_centroids (Dict[int, Any]): Centroid positions of the domains.

        Returns:
            float: The change in total distance the swap would cause (negative means improvement).
        """
        # Get the list of labels from the dictionary keys
        labels = list(label_positions.keys())
        label_i, label_j = labels[i], labels[j]
        pos_i, pos_j = label_positions[label_i], label_positions[label_j]
        centroid_i, centroid_j = domain_centroids[label_i], domain_centroids[label_j]
        # Only the two swapped labels' distances change, so compare those terms before and after
        current_terms = np.linalg.norm(centroid_i - pos_i) + np.linalg.norm(centroid_j - pos_j)
        swapped_terms = np.linalg.norm(centroid_i - pos_j) + np.linalg.norm(centroid_j - pos_i)
        return float(swapped_terms - current_terms)

    def _apply_str_transformation(
        self, words: List[str], transformation: Union[str, Dict[str, str]]
    ) -> List[str]:
        """
        Apply a user-specified case transformation to each word in the list without appending duplicates.

        Args:
            words (List[str]): A list of words to transform.
            transformation (Union[str, Dict[str, str]]): A single transformation (e.g., 'lower', 'upper', 'title', 'capitalize')
                or a dictionary mapping cases ('lower', 'upper', 'title') to transformations (e.g., 'lower'='upper').

        Returns:
            List[str]: A list of transformed words with no duplicates.
        """
        # Initialize a list to store transformed words
        transformed_words = []
        for word in words:
            # Split word into subwords by space
            subwords = word.split(" ")
            transformed_subwords = []
            # Apply transformation to each subword
            for subword in subwords:
                transformed_subword = subword  # Start with the original subword
                # If transformation is a string, apply it to all subwords
                if isinstance(transformation, str):
                    if hasattr(subword, transformation):
                        transformed_subword = getattr(subword, transformation)()

                # If transformation is a dictionary, apply case-specific transformations
                elif isinstance(transformation, dict):
                    for case_type, transform in transformation.items():
                        if case_type == "lower" and subword.islower() and transform:
                            transformed_subword = getattr(subword, transform)()
                        elif case_type == "upper" and subword.isupper() and transform:
                            transformed_subword = getattr(subword, transform)()
                        elif case_type == "title" and subword.istitle() and transform:
                            transformed_subword = getattr(subword, transform)()

                # Append the transformed subword to the list
                transformed_subwords.append(transformed_subword)

            # Rejoin the transformed subwords into a single string to preserve structure
            transformed_word = " ".join(transformed_subwords)
            # Only append if the transformed word is not already in the list
            if transformed_word not in transformed_words:
                transformed_words.append(transformed_word)

        return transformed_words
