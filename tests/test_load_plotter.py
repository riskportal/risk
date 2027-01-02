"""
tests/test_load_plotter
~~~~~~~~~~~~~~~~~~~~~~~
"""

import copy
from types import SimpleNamespace

import matplotlib
import numpy as np
import matplotlib.pyplot as plt
import pytest
from matplotlib.path import Path
from matplotlib.text import Annotation

from risk.network.plotter._labels import Labels, TERM_DELIMITER
from risk.network.plotter._utils.colors import _blend_colors_perceptually, to_rgba
from risk.network.plotter._utils.placement import slide_labels_inward
from risk.network.plotter._utils.layout import FITTED_MARGIN, calculate_fitted_perimeter

# NOTE: Displaying plots during testing can cause the program to hang. Avoid including plot displays in tests.
matplotlib.use("Agg")  # non-GUI backend


def initialize_plotter(risk, graph):
    """
    Initialize the plotter with specified settings.

    Args:
        risk: The RISK object instance used for plotting.
        graph: The graph object to be plotted.

    Returns:
        Plotter: The initialized plotter object.
    """
    return risk.load_plotter(
        graph=graph,
        figsize=(15, 15),
        background_color="black",
        background_alpha=1.0,
    )


def plot_title(plotter):
    """
    Plot a title and subtitle on the network graph with preset parameters.

    Args:
        plotter: The initialized plotter object.
    """
    try:
        plotter.plot_title(
            title="Yeast Protein-Protein Interaction Network",
            subtitle="Michaelis et al., 2023",
            title_fontsize=20,
            subtitle_fontsize=14,
            font="DejaVu Sans",
            title_color="black",
            subtitle_color="gray",
            title_x=0.5,
            title_y=0.975,
            title_space_offset=0.075,
            subtitle_offset=0.025,
        )
    finally:
        plt.close("all")


def plot_perimeter(plotter):
    """
    Plot a perimeter around the network using the plotter.

    Args:
        plotter: The initialized plotter object.
    """
    try:
        plotter.plot_perimeter(
            kind="circle",
            scale=1.05,
            center_offset_x=0.0,
            center_offset_y=0.0,
            linestyle="dashed",
            linewidth=1.5,
            color="black",
            outline_alpha=1.0,
            fill_alpha=0.0,
        )
    finally:
        plt.close("all")


def plot_network(plotter):
    """
    Plot the full network using the plotter.

    Args:
        plotter: The initialized plotter object.
    """
    try:
        plotter.plot_network(
            node_size=plotter.get_annotated_node_sizes(
                significant_size=100, nonsignificant_size=25
            ),
            node_shape="o",
            edge_width=0.0,
            node_color=plotter.get_annotated_node_colors(
                cmap="gist_rainbow",
                blend_colors=True,
                blend_gamma=2.2,
                min_scale=0.25,
                max_scale=1.0,
                scale_factor=0.5,
                alpha=1.0,
                nonsignificant_color="white",
                nonsignificant_alpha=0.1,
                ids_to_colors=None,
                random_seed=887,
            ),
            node_edgecolor="black",
            edge_color="white",
            node_alpha=0.1,
            edge_alpha=1.0,
        )
    finally:
        plt.close("all")


def plot_subnetwork(plotter):
    """
    Plot a specific subnetwork using the plotter.

    Args:
        plotter: The initialized plotter object.
    """
    try:
        plotter.plot_subnetwork(
            nodes=[
                "LSM1",
                "LSM2",
                "LSM3",
                "LSM4",
                "LSM5",
                "LSM6",
                "LSM7",
                "PAT1",
            ],
            node_size=250,
            node_shape="^",
            edge_width=0.5,
            node_color="skyblue",
            node_edgecolor="black",
            edge_color="white",
            node_alpha=0.5,
            edge_alpha=0.5,
        )
    finally:
        plt.close("all")


def plot_contours(plotter):
    """
    Plot contours on the network using the plotter.

    Args:
        plotter: The initialized plotter object.
    """
    try:
        plotter.plot_contours(
            levels=5,
            bandwidth=0.8,
            grid_size=250,
            alpha=0.2,
            color=plotter.get_annotated_contour_colors(
                cmap="gist_rainbow", ids_to_colors=None, random_seed=887
            ),
        )
    finally:
        plt.close("all")


def plot_subcontour(plotter):
    """
    Plot subcontours on a specific subnetwork using the plotter.

    Args:
        plotter: The initialized plotter object.
    """
    try:
        plotter.plot_subcontour(
            nodes=[
                "LSM1",
                "LSM2",
                "LSM3",
                "LSM4",
                "LSM5",
                "LSM6",
                "LSM7",
                "PAT1",
            ],
            levels=5,
            bandwidth=0.8,
            grid_size=250,
            alpha=0.2,
            color="white",
        )
    finally:
        plt.close("all")


def plot_labels(plotter):
    """
    Plot labels on the network using the plotter.

    Args:
        plotter: The initialized plotter object.
    """
    try:
        plotter.plot_labels(
            scale=1.25,
            offset=0.10,
            font="DejaVu Sans",
            fontcase={"lower": "title"},
            fontsize=10,
            fontcolor=plotter.get_annotated_label_colors(
                cmap="gist_rainbow", ids_to_colors=None, random_seed=887
            ),
            fontalpha=None,
            arrow_linewidth=1,
            arrow_style="->",
            arrow_color=plotter.get_annotated_label_colors(
                cmap="gist_rainbow", ids_to_colors=None, random_seed=887
            ),
            arrow_alpha=None,
            arrow_base_shrink=0.0,
            arrow_tip_shrink=0.0,
            max_labels=10,
            min_label_lines=2,
            max_label_lines=4,
            min_chars_per_line=3,
            max_chars_per_line=20,
            words_to_omit=["process", "biosynthetic"],
            overlay_ids=False,
            ids_to_keep=None,
            ids_to_labels=None,
            label_mode="compressed",
        )
    finally:
        plt.close("all")


def plot_sublabel(plotter):
    """
    Plot a specific sublabel on the network using the plotter.

    Args:
        plotter: The initialized plotter object.
    """
    try:
        plotter.plot_sublabel(
            nodes=[
                "LSM1",
                "LSM2",
                "LSM3",
                "LSM4",
                "LSM5",
                "LSM6",
                "LSM7",
                "PAT1",
            ],
            label="LSM1-7-PAT1 Complex",
            radial_position=73,
            scale=1.6,
            offset=0.10,
            font="DejaVu Sans",
            fontsize=14,
            fontcolor="white",
            arrow_linewidth=1.5,
            arrow_color="white",
            fontalpha=0.5,
            arrow_alpha=0.5,
        )
    finally:
        plt.close("all")


def test_initialize_plotter(risk_obj, graph):
    """
    Test initializing the plotter object with a graph.

    Args:
        risk_obj: The RISK object instance used for initializing the plotter.
        graph: The graph object to be plotted.
    """
    plotter = initialize_plotter(risk_obj, graph)

    assert plotter is not None  # Ensure the plotter is initialized
    assert hasattr(plotter, "graph")  # Check that the plotter has a graph attribute


def test_plot_title(risk_obj, graph):
    """
    Test the basic plotting of title and subtitle on the network graph.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object to be plotted.
    """
    plotter = initialize_plotter(risk_obj, graph)
    plot_title(plotter)

    assert plotter is not None  # Ensure the plotter is initialized


def test_plot_perimeter(risk_obj, graph):
    """
    Test plotting a perimeter around the network using the plotter.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object to be plotted.
    """
    plotter = initialize_plotter(risk_obj, graph)
    plot_perimeter(plotter)

    assert plotter is not None  # Ensure the plotter is initialized


def test_fitted_perimeter_closes_round_every_node_and_follows_a_square():
    """
    Test that the fitted perimeter holds every node and, for a square network, is the square grown by the margin.
    """
    rng = np.random.default_rng(0)
    nodes = rng.normal(size=(200, 2))
    perimeter = calculate_fitted_perimeter(nodes)
    hull = Path(perimeter)
    assert all(hull.contains_points(nodes))

    square = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    margin = 10.0 / 2 * FITTED_MARGIN
    assert perimeter_bounds(calculate_fitted_perimeter(square)) == pytest.approx(
        (-margin, -margin, 10.0 + margin, 10.0 + margin)
    )


def test_plot_perimeter_rejects_an_unknown_kind(risk_obj, graph):
    """
    Test that an unknown perimeter kind is an error that names the allowed kinds.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object to be plotted.
    """
    plotter = initialize_plotter(risk_obj, graph)
    try:
        with pytest.raises(ValueError, match="'circle' or 'fitted'"):
            plotter.plot_perimeter(kind="contour")
    finally:
        plt.close("all")


def test_plot_network(risk_obj, graph):
    """
    Test plotting the full network using the plotter.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object to be plotted.
    """
    plotter = initialize_plotter(risk_obj, graph)
    plot_network(plotter)

    assert plotter is not None  # Ensure the plotter is initialized


def test_plot_subnetwork(risk_obj, graph):
    """
    Test plotting a subnetwork using the plotter.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object containing the subnetwork to be plotted.
    """
    plotter = initialize_plotter(risk_obj, graph)
    plot_subnetwork(plotter)

    assert plotter is not None  # Ensure the plotter is initialized


def test_plot_contours(risk_obj, graph):
    """
    Test plotting contours on the network using the plotter.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object on which contours will be plotted.
    """
    plotter = initialize_plotter(risk_obj, graph)
    plot_contours(plotter)

    assert plotter is not None  # Ensure the plotter is initialized


def test_plot_subcontour(risk_obj, graph):
    """
    Test plotting subcontours on the network using the plotter.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object on which subcontours will be plotted.
    """
    plotter = initialize_plotter(risk_obj, graph)
    plot_subcontour(plotter)

    assert plotter is not None  # Ensure the plotter is initialized


def test_plot_labels(risk_obj, graph):
    """
    Test plotting labels on the network using the plotter.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object on which labels will be plotted.
    """
    plotter = initialize_plotter(risk_obj, graph)
    plot_labels(plotter)

    assert plotter is not None  # Ensure the plotter is initialized


def test_label_positions_turn_the_ring_to_shorten_the_total_distance(graph):
    """
    Test that turning the label ring leaves the labels nearer their domains than the unturned ring.

    Args:
        graph: The graph object whose labels are placed.
    """
    _, ax = plt.subplots()
    try:
        labeler = Labels(graph=graph, ax=ax)
        rng = np.random.default_rng(0)
        centroids = {domain: rng.normal(size=2) * 0.7 for domain in range(12)}
        center, radius, offset = (0.0, 0.0), 1.0, 0.1

        unturned = labeler._optimize_label_positions(
            dict(
                zip(
                    centroids,
                    labeler._calculate_equidistant_positions_around_center(
                        center, radius, offset, len(centroids)
                    ),
                )
            ),
            centroids,
        )
        turned = labeler._calculate_best_label_positions(centroids, center, radius, offset)

        assert labeler._calculate_total_distance(
            turned, centroids
        ) < labeler._calculate_total_distance(unturned, centroids)
    finally:
        plt.close("all")


def test_blended_colors_stay_within_the_unit_range():
    """
    Test that blending opaque colors never rounds a channel above 1, which to_rgba would reject.
    """
    significances = [
        0.6984467305709401,
        0.3989214239791038,
        0.14509650502241123,
    ]  # rounds to 1.0000000000000002
    blended = _blend_colors_perceptually([(0.2, 0.4, 0.9, 1.0)] * 3, significances)

    assert max(blended) <= 1.0
    to_rgba(color=blended, alpha=None)  # raised ValueError before the clip


def test_slide_labels_inward_stops_at_a_node_and_clears_other_labels():
    """
    Test that a label slides in until its box would touch a node, and a second label stops behind the first.
    """
    nodes = np.array([[3.0, 0.0], [0.0, 0.0]])
    half = (1.0, 0.5)
    placed = slide_labels_inward(
        starts={1: np.array([10.0, 0.0]), 2: np.array([12.0, 0.0])},
        targets={1: np.array([0.0, 0.0]), 2: np.array([0.0, 0.0])},
        half_sizes={1: half, 2: half},
        node_coordinates=nodes,
    )

    # Label 1's left edge stops at the node (x = 3); label 2 stops against label 1's right edge
    assert 4.0 <= placed[1][0] < 4.0 + 0.3 * 0.5
    assert placed[2][0] >= placed[1][0] + 2 * half[0]
    assert list(placed) == [1, 2]  # the order of the starts is kept


def test_slide_labels_inward_moves_a_label_out_when_its_start_is_blocked():
    """
    Test that a label that starts on a node moves away from its target to the first free place.
    """
    nodes = np.array([[10.0, 0.0]])
    placed = slide_labels_inward(
        starts={1: np.array([10.0, 0.0])},
        targets={1: np.array([0.0, 0.0])},
        half_sizes={1: (1.0, 0.5)},
        node_coordinates=nodes,
    )

    assert placed[1][0] > 10.0 + 1.0  # clear of the node, on the side away from the target


def test_slide_labels_inward_leaves_a_label_without_size_at_its_start():
    """
    Test that a blank label, which has no size to slide by, stays where it starts.
    """
    start = np.array([10.0, 0.0])

    placed = slide_labels_inward(
        starts={1: start},
        targets={1: np.array([0.0, 0.0])},
        half_sizes={1: (0.0, 0.0)},
        node_coordinates=np.array([[0.0, 0.0]]),
    )

    assert np.array_equal(placed[1], start)


def test_plot_labels_fitted_keeps_labels_off_nodes_and_each_other(risk_obj, graph):
    """
    Test that fitted placement clears the nodes the ring lays labels over, and that an unknown placement is an error.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object to be plotted.
    """

    def labels_on_nodes(placement):
        plotter = initialize_plotter(risk_obj, graph)
        try:
            plotter.plot_labels(placement=placement)
            on_nodes = 0
            for label in (a for a in plotter.ax.texts if isinstance(a, Annotation)):
                half_width, half_height = plotter._measure_label_half_size(
                    label.get_text(), "DejaVu Sans", 10
                )
                x, y = label.xyann
                nodes = graph.node_coordinates
                on_nodes += bool(
                    (
                        (nodes[:, 0] > x - half_width)
                        & (nodes[:, 0] < x + half_width)
                        & (nodes[:, 1] > y - half_height)
                        & (nodes[:, 1] < y + half_height)
                    ).any()
                )
            return on_nodes
        finally:
            plt.close("all")

    assert (
        labels_on_nodes("ring") > 0
    )  # the test network is a square, so the ring crosses its corners
    assert labels_on_nodes("fitted") == 0
    plotter = initialize_plotter(risk_obj, graph)
    try:
        with pytest.raises(ValueError, match="'ring' or 'fitted'"):
            plotter.plot_labels(placement="beside")
    finally:
        plt.close("all")


def test_label_target_is_the_nearest_node_that_is_not_stray():
    """
    Test that a label's arrow ends on the domain's node nearest the label and skips a stray node.
    """
    _, ax = plt.subplots()
    try:
        coordinates = np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5], [9.0, 0.5]]
        )
        labeler = Labels(graph=SimpleNamespace(node_coordinates=coordinates), ax=ax)
        nodes = list(range(len(coordinates)))
        centroid = coordinates[4]

        # The stray node (9, 0.5) is nearest the label but lies beyond the fence
        target = labeler._calculate_label_target(nodes, centroid, (10.0, 0.5))
        assert np.array_equal(target, [1.0, 0.0])
        # From the left, the nearest node is the body's own
        target = labeler._calculate_label_target(nodes, centroid, (-5.0, 1.0))
        assert np.array_equal(target, [0.0, 1.0])
        # Three nodes or fewer have no fence, so the nearest node is taken
        target = labeler._calculate_label_target([0, 1, 5], coordinates[0], (10.0, 0.5))
        assert np.array_equal(target, [9.0, 0.5])
    finally:
        plt.close("all")


def test_balance_lines_strands_no_short_word(graph):
    """
    Test that the words of a label are set again as evenly as they go, in the fewest lines allowed.

    Args:
        graph: The graph object whose labels are wrapped.
    """
    _, ax = plt.subplots()
    try:
        labeler = Labels(graph=graph, ax=ax)
        lines = ["nuclear pore nucleus", "export", "nuclear", "nucleocytoplasmic"]
        assert labeler._balance_lines(lines, 20) == [
            "nuclear pore nucleus",
            "export nuclear",
            "nucleocytoplasmic",
        ]
        assert labeler._balance_lines(["aa bb cc"], 14, at_least=2) == ["aa bb", "cc"]
        # A word longer than a line keeps its own, and a word cut at its hyphen is joined again
        assert labeler._balance_lines(["gluconeogenesis of"], 8) == ["gluconeogenesis", "of"]
        assert labeler._balance_lines(["interferon-", "gamma"], 20) == ["interferon-gamma"]
        assert labeler._balance_lines([""], 8) == []
    finally:
        plt.close("all")


def test_label_positions_are_empty_without_labeled_domains(graph):
    """
    Test that no positions are calculated when no domain is labeled.

    Args:
        graph: The graph object whose labels are placed.
    """
    _, ax = plt.subplots()
    try:
        labeler = Labels(graph=graph, ax=ax)

        assert labeler._calculate_best_label_positions({}, (0.0, 0.0), 1.0, 0.1) == {}
    finally:
        plt.close("all")


def test_combine_words_breaks_a_long_hyphenated_word_at_its_hyphen(graph):
    """
    Test that a hyphenated word longer than a line is broken after its hyphen instead of dropped.

    Args:
        graph: The graph object whose labels are combined.
    """
    _, ax = plt.subplots()
    try:
        labeler = Labels(graph=graph, ax=ax)

        combined = labeler._combine_words(["interferon-gamma", "response"], 12, 4)

        assert combined == TERM_DELIMITER.join(["interferon-", "gamma", "response"])
    finally:
        plt.close("all")


def test_combine_words_keeps_a_word_that_fits_or_has_no_hyphen(graph):
    """
    Test that a word that fits a line is left whole and a word too long with no hyphen is still dropped.

    Args:
        graph: The graph object whose labels are combined.
    """
    _, ax = plt.subplots()
    try:
        labeler = Labels(graph=graph, ax=ax)

        combined = labeler._combine_words(["fits-ok", "gluconeogenesis"], 12, 4)

        assert combined == "fits-ok"
    finally:
        plt.close("all")


def test_combine_words_keeps_long_words_when_no_word_fits_a_line(graph):
    """
    Test that words all longer than a line take a line each instead of leaving an empty label.

    Args:
        graph: The graph object whose labels are combined.
    """
    _, ax = plt.subplots()
    try:
        labeler = Labels(graph=graph, ax=ax)
        words = ["mitochondrial", "transcription", "gluconeogenesis"]

        assert labeler._combine_words(words, 12, 2) == TERM_DELIMITER.join(words[:2])
        assert labeler._combine_words([], 12, 2) == ""
    finally:
        plt.close("all")


def test_plot_sublabel(risk_obj, graph):
    """
    Test plotting a sublabel on the network using the plotter.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object on which the sublabel will be plotted.
    """
    plotter = initialize_plotter(risk_obj, graph)
    plot_sublabel(plotter)

    assert plotter is not None  # Ensure the plotter is initialized


@pytest.mark.parametrize(
    "title, subtitle, title_fontsize, subtitle_fontsize, title_color, subtitle_color, title_x, title_y, title_space_offset, subtitle_offset, font",
    [
        (
            "Metabolic Network",
            "Enrichment Analysis",
            16,
            12,
            "white",
            "red",
            0.5,
            0.95,
            0.05,
            0.03,
            "DejaVu Sans",
        ),  # Test case 1
        (
            "Cluster Analysis",
            "K-means Results",
            20,
            14,
            "yellow",
            "blue",
            0.3,
            0.975,
            0.075,
            0.025,
            "Verdana",
        ),  # Test case 2
    ],
)
def test_plot_title_with_custom_params(
    risk_obj,
    graph,
    title,
    subtitle,
    title_fontsize,
    subtitle_fontsize,
    title_color,
    subtitle_color,
    title_x,
    title_y,
    title_space_offset,
    subtitle_offset,
    font,
):
    """
    Test the plot_title method with different title and subtitle configurations.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object to be plotted.
        title (str): The title of the plot.
        subtitle (str): The subtitle of the plot.
        title_fontsize (int): Font size of the title.
        subtitle_fontsize (int): Font size of the subtitle.
        title_color (str): Color of the title text.
        subtitle_color (str): Color of the subtitle text.
        title_x (float): Position of the title in figure coordinates (0-1).
        title_y (float): Position of the title in figure coordinates (0-1).
        title_space_offset (float): Fraction of figure height to leave for the space above the plot.
        subtitle_offset (float): Offset factor to position the subtitle below the title.
        font (str): Font family used for both title and subtitle.
    """
    plotter = initialize_plotter(risk_obj, graph)
    try:
        plotter.plot_title(
            title=title,
            subtitle=subtitle,
            title_fontsize=title_fontsize,
            subtitle_fontsize=subtitle_fontsize,
            title_color=title_color,
            subtitle_color=subtitle_color,
            title_x=title_x,
            title_y=title_y,
            title_space_offset=title_space_offset,
            subtitle_offset=subtitle_offset,
            font=font,
        )
    finally:
        plt.close("all")


@pytest.mark.parametrize("kind", ["circle", "fitted"])
@pytest.mark.parametrize(
    "color, outline_alpha, fill_alpha, scale, linestyle, linewidth, center_offset_x, center_offset_y",
    [
        (
            "white",
            None,
            None,
            1.05,
            "solid",
            1.5,
            0.0,
            0.0,
        ),  # Test case 1
        (
            (0.5, 0.8, 1.0),
            0.5,
            0.5,
            1.1,
            "dashed",
            2.0,
            -0.2,
            0.1,
        ),  # Test case 2
        (
            "black",
            0.8,
            0.3,
            0.9,
            "dotted",
            1.0,
            0.5,
            -0.3,
        ),  # Test case 3
    ],
)
def test_plot_perimeter_with_custom_params(
    risk_obj,
    graph,
    kind,
    color,
    outline_alpha,
    fill_alpha,
    scale,
    linestyle,
    linewidth,
    center_offset_x,
    center_offset_y,
):
    """
    Test plot_perimeter with different color, alpha, and style parameters.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object to be plotted.
        kind: The shape of the perimeter.
        color: The color parameter for the perimeter.
        outline_alpha: The transparency of the perimeter (outline).
        fill_alpha: The transparency of the circle's fill.
        scale: Scaling factor for the perimeter diameter.
        linestyle: The line style for the circle's outline.
        linewidth: The thickness of the circle's outline.
        center_offset_x: The x-coordinate offset of the circle's center.
        center_offset_y: The y-coordinate offset of the circle's center.
    """
    plotter = initialize_plotter(risk_obj, graph)
    try:
        plotter.plot_perimeter(
            kind=kind,
            scale=scale,
            center_offset_x=center_offset_x,
            center_offset_y=center_offset_y,
            linestyle=linestyle,
            linewidth=linewidth,
            color=color,
            outline_alpha=outline_alpha,
            fill_alpha=fill_alpha,
        )
    finally:
        plt.close("all")


@pytest.mark.parametrize(
    "node_color, cmap, nonsignificant_color, nonsignificant_alpha, ids_to_colors, edge_color, node_edgecolor, node_alpha, edge_alpha, node_size, node_shape, edge_width, node_edgewidth",
    [
        (
            None,
            "gist_rainbow",
            "white",
            None,
            None,
            "black",
            "blue",
            None,
            None,
            100,
            "o",
            0.0,
            1.5,
        ),
        (
            [(0.2, 0.6, 0.8)],
            None,
            (1.0, 1.0, 0.5),
            0.5,
            {1: "orange"},
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            0.5,
            0.5,
            150,
            "^",
            1.0,
            2.0,
        ),
        (
            ["green", "blue", "red"],
            None,
            "yellow",
            0.2,
            {1: (1.0, 0.0, 0.0)},
            "grey",
            "red",
            0.8,
            0.9,
            120,
            "s",
            2.0,
            3.0,
        ),
        (
            [(0.1, 0.2, 0.3, 0.8), (0.3, 0.4, 0.5, 1.0)],
            None,
            "yellow",
            0.4,
            {1: (0.1, 0.2, 0.3, 0.8)},
            "grey",
            "black",
            0.7,
            0.5,
            100,
            "o",
            1.0,
            2.0,
        ),
        (
            ["red", "green", "blue"],
            "viridis",
            "white",
            None,
            {1: "red"},
            "black",
            "blue",
            None,
            None,
            100,
            "o",
            1.0,
            2.0,
        ),
    ],
)
def test_plot_network_with_custom_params(
    risk_obj,
    graph,
    node_color,
    cmap,
    nonsignificant_color,
    nonsignificant_alpha,
    ids_to_colors,
    edge_color,
    node_edgecolor,
    node_alpha,
    edge_alpha,
    node_size,
    node_shape,
    edge_width,
    node_edgewidth,
):
    """
    Test plot_network with different node, edge, and node edge colors, sizes, edge widths, node edge widths, and alpha values.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object to be plotted.
        node_color: The color of the network nodes.
        cmap: Colormap to use for node colors if node_color is None.
        nonsignificant_color: The color for non-significant nodes.
        nonsignificant_alpha: The transparency of the non-significant nodes.
        ids_to_colors: A dictionary mapping domain IDs to specific colors.
        edge_color: The color of the network edges.
        node_edgecolor: The color of the node edges.
        node_alpha: The transparency of the nodes.
        edge_alpha: The transparency of the edges.
        node_size: The size of the nodes.
        node_shape: The shape of the nodes.
        edge_width: The width of the edges.
        node_edgewidth: The width of the edges around the nodes.
    """
    plotter = initialize_plotter(risk_obj, graph)
    try:
        # Test different color formats
        node_colors = [
            plotter.get_annotated_node_colors(
                cmap=cmap,
                color=node_color,
                blend_colors=True,
                blend_gamma=2.2,
                min_scale=0.5,
                max_scale=1.0,
                scale_factor=0.5,
                nonsignificant_color=nonsignificant_color,
                nonsignificant_alpha=nonsignificant_alpha,
                ids_to_colors=ids_to_colors,
                random_seed=887,
            ),
            node_color,
        ]
        for node_color in node_colors:
            plotter.plot_network(
                node_size=plotter.get_annotated_node_sizes(
                    significant_size=100, nonsignificant_size=node_size
                ),
                edge_width=edge_width,
                node_color=node_color,
                node_edgecolor=node_edgecolor,
                node_edgewidth=node_edgewidth,
                edge_color=edge_color,
                node_shape=node_shape,
                node_alpha=node_alpha,
                edge_alpha=edge_alpha,
            )
    finally:
        plt.close("all")


@pytest.mark.parametrize(
    "node_color, edge_color, node_edgecolor, node_size, edge_width, node_alpha, edge_alpha, node_shape",
    [
        ("white", "black", "blue", 250, 0.0, None, None, "^"),
        ((0.2, 0.6, 0.8), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 300, 0.5, 0.5, 0.5, "s"),
        ("green", "gray", "red", 200, 1.0, 0.8, 0.9, "o"),
    ],
)
def test_plot_subnetwork_with_custom_params(
    risk_obj,
    graph,
    node_color,
    edge_color,
    node_edgecolor,
    node_size,
    edge_width,
    node_alpha,
    edge_alpha,
    node_shape,
):
    """
    Test plot_subnetwork with different node, edge, and node edge colors, sizes, edge widths, shapes, and alpha values.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object to be plotted.
        node_color: The color of the network nodes.
        edge_color: The color of the network edges.
        node_edgecolor: The color of the node edges.
        node_size: The size of the nodes.
        edge_width: The width of the edges.
        node_alpha: The transparency of the nodes.
        edge_alpha: The transparency of the edges.
        node_shape: The shape of the nodes.
    """
    plotter = initialize_plotter(risk_obj, graph)
    try:
        # Nodes are grouped into a single list
        plotter.plot_subnetwork(
            nodes=[
                "LSM1",
                "LSM2",
                "LSM3",
                "LSM4",
                "LSM5",
                "LSM6",
                "LSM7",
                "PAT1",
            ],
            node_size=node_size,
            edge_width=edge_width,
            node_color=node_color,
            node_edgecolor=node_edgecolor,
            edge_color=edge_color,
            node_shape=node_shape,
            node_alpha=node_alpha,
            edge_alpha=edge_alpha,
        )
        # Nodes are grouped into two lists
        plotter.plot_subnetwork(
            nodes=[
                [
                    "LSM1",
                    "LSM2",
                    "LSM3",
                ],
                [
                    "LSM4",
                    "LSM5",
                    "LSM6",
                    "LSM7",
                    "PAT1",
                ],
            ],
            node_size=node_size,
            edge_width=edge_width,
            node_color=node_color,
            node_edgecolor=node_edgecolor,
            edge_color=edge_color,
            node_shape=node_shape,
            node_alpha=node_alpha,
            edge_alpha=edge_alpha,
        )
    finally:
        plt.close("all")


@pytest.mark.parametrize(
    "color, alpha, fill_alpha, levels, bandwidth, grid_size, linestyle, linewidth",
    [
        (None, None, None, 5, 0.8, 250, "solid", 1.5),  # Test case with annotated colors
        ("red", 0.5, 0.3, 6, 1.0, 300, "dashed", 2.0),  # Single string color
        ((0.2, 0.6, 0.8), 0.3, 0.15, 4, 0.6, 200, "dotted", 1.0),  # RGB tuple
        (["red", "green", "blue"], 0.7, 0.4, 8, 1.2, 350, "dashdot", 1.8),  # List of string colors
        (
            [(0.1, 0.2, 0.3, 0.8), (0.4, 0.5, 0.6, 1.0)],
            0.9,
            0.5,
            10,
            0.9,
            280,
            "solid",
            1.2,
        ),  # List of RGBA colors
    ],
)
def test_plot_contours_with_custom_params(
    risk_obj,
    graph,
    color,
    alpha,
    fill_alpha,
    levels,
    bandwidth,
    grid_size,
    linestyle,
    linewidth,
):
    """
    Test plot_contours with different color formats, alpha values, fill_alpha values, contour levels, bandwidths, grid sizes, and line styles.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object on which contours will be plotted.
        color: The color of the contours (None for annotated, string, or RGB tuple).
        alpha: The transparency of the contour lines.
        fill_alpha: The transparency of the contour fill.
        levels: The number of contour levels.
        bandwidth: The bandwidth for KDE smoothing.
        grid_size: The grid size for contour resolution.
        linestyle: The line style for the contour lines.
        linewidth: The width of the contour lines.
    """
    plotter = initialize_plotter(risk_obj, graph)
    try:
        # Test different color formats
        contour_colors = [
            plotter.get_annotated_contour_colors(
                cmap="gist_rainbow",
                color=color,
                blend_colors=False,
                blend_gamma=2.2,
                min_scale=0.8,
                max_scale=1.0,
                scale_factor=1.0,
                ids_to_colors=None,
                random_seed=887,
            ),
            color,
        ]
        for color in contour_colors:
            plotter.plot_contours(
                levels=levels,
                bandwidth=bandwidth,
                grid_size=grid_size,
                alpha=alpha,
                fill_alpha=fill_alpha,
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
            )
    finally:
        plt.close("all")


@pytest.mark.parametrize(
    "color, alpha, fill_alpha, levels, bandwidth, grid_size, linestyle, linewidth",
    [
        (
            "red",
            None,
            None,
            5,
            0.8,
            250,
            "solid",
            1.5,
        ),  # Test case 1
        (
            (0.2, 0.6, 0.8),
            0.3,
            0.1,
            4,
            1.0,
            300,
            "dashed",
            2.0,
        ),  # Test case 2
    ],
)
def test_plot_subcontour_with_custom_params(
    risk_obj,
    graph,
    color,
    alpha,
    fill_alpha,
    levels,
    bandwidth,
    grid_size,
    linestyle,
    linewidth,
):
    """
    Test plot_subcontour with different color formats, alpha values, fill_alpha values, contour levels, bandwidths, grid sizes, and line styles.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object on which subcontours will be plotted.
        color: The color of the subcontours (string or RGB tuple).
        alpha: The transparency of the contour lines.
        fill_alpha: The transparency of the contour fill.
        levels: The number of contour levels.
        bandwidth: The bandwidth for KDE smoothing.
        grid_size: The grid size for contour resolution.
        linestyle: The line style for the contour lines.
        linewidth: The width of the contour lines.
    """
    plotter = initialize_plotter(risk_obj, graph)
    try:
        # Nodes are grouped into a single list
        plotter.plot_subcontour(
            nodes=[
                "LSM1",
                "LSM2",
                "LSM3",
                "LSM4",
                "LSM5",
                "LSM6",
                "LSM7",
                "PAT1",
            ],
            levels=levels,
            bandwidth=bandwidth,
            grid_size=grid_size,
            alpha=alpha,
            fill_alpha=fill_alpha,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
        )
        # Nodes are grouped into two lists
        plotter.plot_subcontour(
            nodes=[
                [
                    "LSM1",
                    "LSM2",
                    "LSM3",
                ],
                [
                    "LSM4",
                    "LSM5",
                    "LSM6",
                    "LSM7",
                    "PAT1",
                ],
            ],
            levels=levels,
            bandwidth=bandwidth,
            grid_size=grid_size,
            alpha=alpha,
            fill_alpha=fill_alpha,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
        )
    finally:
        plt.close("all")


@pytest.mark.parametrize(
    "scale, offset, font, fontcase, fontsize, fontcolor, font_alpha, arrow_linewidth, arrow_style, arrow_color, arrow_alpha, arrow_base_shrink, arrow_tip_shrink, max_labels, min_label_lines, max_label_lines, min_chars_per_line, max_chars_per_line, overlay_ids, ids_to_keep, ids_to_labels",
    [
        (
            1.25,
            0.10,
            "DejaVu Sans",
            None,
            10,
            None,
            None,
            1,
            "->",
            None,
            None,
            5,
            3,
            10,
            2,
            4,
            3,
            10,
            False,
            None,
            None,
        ),  # Test case 1 (annotated colors)
        (
            1.5,
            0.15,
            "Helvetica",
            None,
            12,
            "red",
            0.5,
            2,
            "-|>",
            "blue",
            0.5,
            8,
            4,
            5,
            1,
            5,
            4,
            15,
            True,
            ["LSM1", "LSM2"],
            None,
        ),  # Test case 2 (single color)
        (
            1.35,
            0.12,
            "Times New Roman",
            None,
            14,
            (0.2, 0.6, 0.8),
            0.3,
            1.5,
            "<|-",
            (1.0, 0.0, 0.0),
            0.3,
            10,
            5,
            8,
            3,
            6,
            2,
            20,
            False,
            ["LSM1", "LSM3"],
            {1: "custom label"},
        ),  # Test case 3 (RGB color)
        (
            1.4,
            0.11,
            "Courier New",
            None,
            11,
            ["red", "green", "blue"],
            0.7,
            1,
            "->",
            ["yellow", "cyan", "magenta"],
            0.7,
            7,
            4,
            6,
            2,
            5,
            3,
            12,
            True,
            None,
            None,
        ),  # Test case 4 (list of colors)
        (
            1.2,
            0.09,
            "Verdana",
            None,
            13,
            [(0.1, 0.2, 0.3, 0.8), (0.4, 0.5, 0.6, 1.0)],
            0.9,
            2,
            "-|>",
            [(0.5, 0.5, 0.5, 0.5), (0.8, 0.2, 0.3, 1.0)],
            0.9,
            9,
            5,
            7,
            3,
            6,
            4,
            18,
            False,
            None,
            None,
        ),  # Test case 5 (list of RGBA colors)
    ],
)
def test_plot_labels_with_custom_params(
    risk_obj,
    graph,
    scale,
    offset,
    font,
    fontcase,
    fontsize,
    fontcolor,
    font_alpha,
    arrow_linewidth,
    arrow_style,
    arrow_color,
    arrow_alpha,
    arrow_base_shrink,
    arrow_tip_shrink,
    max_labels,
    min_label_lines,
    max_label_lines,
    min_chars_per_line,
    max_chars_per_line,
    overlay_ids,
    ids_to_keep,
    ids_to_labels,
):
    """
    Test plot_labels with varying label and arrow customization options, including font colors, alpha values, label placement
        constraints, and additional style parameters.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object on which labels will be plotted.
        scale: Scale factor for positioning labels around the perimeter.
        offset: Offset distance for labels from the perimeter.
        font: Font name for the labels.
        fontcase: Text transformation for the font (e.g., uppercase, lowercase).
        fontsize: Font size for the labels.
        fontcolor: The color of the label text (None for annotated, string, or RGB tuple).
        font_alpha: The transparency of the label text.
        arrow_linewidth: Line width for the arrows pointing to centroids.
        arrow_style: The style of the arrows (e.g., '->', '-|>', '<|-').
        arrow_color: The color of the label arrows (None for annotated, string, or RGB tuple).
        arrow_alpha: The transparency of the label arrows.
        arrow_base_shrink: Distance between the text and the base of the arrow.
        arrow_tip_shrink: Distance between the tip of the arrow and the centroid.
        max_labels: Maximum number of labels to display.
        min_label_lines: Minimum number of words per label.
        max_label_lines: Maximum number of words per label.
        min_chars_per_line: Minimum character count per word in the label.
        max_chars_per_line: Maximum character count per word in the label.
        overlay_ids: Whether to overlay domain IDs in the center of the centroids.
        ids_to_keep: List of IDs to prioritize for labeling.
        ids_to_labels: Dictionary mapping domain IDs to custom labels.
    """
    plotter = initialize_plotter(risk_obj, graph)
    try:
        # Test different color formats
        label_colors = [
            plotter.get_annotated_label_colors(
                cmap="gist_rainbow",
                color=fontcolor,
                blend_colors=True,
                blend_gamma=2.2,
                min_scale=0.5,
                max_scale=1.0,
                scale_factor=0.5,
                ids_to_colors=None,
                random_seed=887,
            ),
            fontcolor,
        ]
        arrow_colors = [
            plotter.get_annotated_label_colors(
                cmap="gist_rainbow",
                color=arrow_color,
                blend_colors=False,
                blend_gamma=2.2,
                min_scale=0.5,
                max_scale=1.0,
                scale_factor=0.5,
                ids_to_colors=None,
                random_seed=887,
            ),
            arrow_color,
        ]
        # Test different color formats
        for fontcolor, arrow_color in zip(label_colors, arrow_colors):
            plotter.plot_labels(
                scale=scale,
                offset=offset,
                font=font,
                fontcase=fontcase,
                fontsize=fontsize,
                fontcolor=fontcolor,
                fontalpha=font_alpha,
                arrow_linewidth=arrow_linewidth,
                arrow_style=arrow_style,
                arrow_color=arrow_color,
                arrow_alpha=arrow_alpha,
                arrow_base_shrink=arrow_base_shrink,
                arrow_tip_shrink=arrow_tip_shrink,
                max_labels=max_labels,
                max_label_lines=max_label_lines,
                min_label_lines=min_label_lines,
                max_chars_per_line=max_chars_per_line,
                min_chars_per_line=min_chars_per_line,
                words_to_omit=["process", "biosynthetic"],
                overlay_ids=overlay_ids,
                ids_to_keep=ids_to_keep,
                ids_to_labels=ids_to_labels,
            )
    finally:
        plt.close("all")


def _drawn_label_texts(plotter):
    """
    Collect the label text drawn on the plotter's axes, with line breaks replaced by spaces.

    Args:
        plotter: The plotter object whose axes hold the drawn labels.

    Returns:
        list: Whitespace-normalized text of each drawn label.
    """
    return [" ".join(text.get_text().split()) for text in plotter.ax.texts]


def _top_terms(graph):
    """
    Collect the highest-scoring term of every domain, whitespace-normalized.

    Args:
        graph: The graph object whose domain info map holds the sorted terms.

    Returns:
        set: The highest-scoring term of each domain.
    """
    return {
        " ".join(domain_info["full_descriptions"][0].split())
        for domain_info in graph.domain_id_to_domain_info_map.values()
    }


def test_plot_labels_top_term_draws_highest_scoring_term(risk_obj, graph):
    """
    Test that label_mode="top_term" labels domains with their highest-scoring term.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object on which labels will be plotted.
    """
    plotter = initialize_plotter(risk_obj, graph)
    try:
        plotter.plot_labels(label_mode="top_term")
        drawn_labels = _drawn_label_texts(plotter)

        assert drawn_labels
        assert set(drawn_labels) <= _top_terms(graph)
    finally:
        plt.close("all")


def test_plot_labels_top_term_ignores_words_to_omit_and_min_label_lines(risk_obj, graph):
    """
    Test that label_mode="top_term" keeps terms verbatim, ignoring words_to_omit and min_label_lines.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object on which labels will be plotted.
    """
    top_terms = _top_terms(graph)
    every_word = {word.lower() for term in top_terms for word in term.split()}
    plotter = initialize_plotter(risk_obj, graph)
    try:
        plotter.plot_labels(
            label_mode="top_term", words_to_omit=list(every_word), min_label_lines=2
        )
        drawn_labels = _drawn_label_texts(plotter)

        assert drawn_labels
        assert set(drawn_labels) <= top_terms
    finally:
        plt.close("all")


def test_plot_labels_top_term_ids_to_labels_takes_precedence(risk_obj, graph):
    """
    Test that an ids_to_labels entry replaces the top-term label of its domain.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object on which labels will be plotted.
    """
    domain_id = next(
        d for d in graph.domain_id_to_domain_info_map if d in graph.domain_id_to_node_ids_map
    )
    top_term = " ".join(
        graph.domain_id_to_domain_info_map[domain_id]["full_descriptions"][0].split()
    )
    plotter = initialize_plotter(risk_obj, graph)
    try:
        plotter.plot_labels(
            label_mode="top_term",
            ids_to_keep=[domain_id],
            ids_to_labels={domain_id: "custom label"},
        )
        drawn_labels = _drawn_label_texts(plotter)

        other_labels = set(drawn_labels) - {"custom label"}

        assert "custom label" in drawn_labels
        assert top_term not in drawn_labels
        assert other_labels and other_labels <= _top_terms(graph)
    finally:
        plt.close("all")


def test_plot_labels_default_label_mode_is_compressed(risk_obj, graph):
    """
    Test that omitting label_mode draws the same labels as label_mode="compressed".

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object on which labels will be plotted.
    """
    default_plotter = initialize_plotter(risk_obj, graph)
    compressed_plotter = initialize_plotter(risk_obj, graph)
    try:
        default_plotter.plot_labels()
        compressed_plotter.plot_labels(label_mode="compressed")
        default_labels = _drawn_label_texts(default_plotter)

        assert default_labels
        assert sorted(default_labels) == sorted(_drawn_label_texts(compressed_plotter))
    finally:
        plt.close("all")


def test_plot_labels_invalid_label_mode_raises(risk_obj, graph):
    """
    Test that an unsupported label_mode raises ValueError.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object on which labels will be plotted.
    """
    plotter = initialize_plotter(risk_obj, graph)
    try:
        with pytest.raises(ValueError, match="label_mode"):
            plotter.plot_labels(label_mode="nonsense")
    finally:
        plt.close("all")


@pytest.mark.parametrize(
    "fontcolor, arrow_color, font_alpha, arrow_alpha, fontsize, radial_position, scale, offset, arrow_linewidth, font, arrow_style, arrow_base_shrink, arrow_tip_shrink",
    [
        (
            "white",
            "white",
            None,
            None,
            14,
            73,
            1.6,
            0.10,
            1.5,
            "DejaVu Sans",
            "->",
            10,
            5,
        ),  # Test case 1
        (
            "red",
            "blue",
            0.5,
            0.5,
            16,
            120,
            1.5,
            0.12,
            2.0,
            "Helvetica",
            "-[",
            15,
            10,
        ),  # Test case 2
        (
            (0.2, 0.6, 0.8),
            (1.0, 0.0, 0.0),
            0.8,
            0.7,
            18,
            45,
            1.4,
            0.08,
            1.8,
            "Times New Roman",
            "<|-",
            12,
            8,
        ),  # Test case 3
    ],
)
def test_plot_sublabel_with_custom_params(
    risk_obj,
    graph,
    fontcolor,
    arrow_color,
    font_alpha,
    arrow_alpha,
    fontsize,
    radial_position,
    scale,
    offset,
    arrow_linewidth,
    font,
    arrow_style,
    arrow_base_shrink,
    arrow_tip_shrink,
):
    """
    Test plot_sublabel with different label and arrow colors, alpha values, label positioning, and other style parameters.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object on which the sublabel will be plotted.
        fontcolor: The color of the label text (string or RGB tuple).
        arrow_color: The color of the label arrows (string or RGB tuple).
        font_alpha: The transparency of the label text.
        arrow_alpha: The transparency of the label arrows.
        fontsize: The size of the label text.
        radial_position: The radial position of the label.
        scale: Scale factor for the label's radial position.
        offset: Offset distance for labels from the perimeter.
        arrow_linewidth: The width of the arrow pointing to the label.
        font: The font used for the label text.
        arrow_style: The style of the arrow pointing to the label.
        arrow_base_shrink: Distance between the text and the base of the arrow.
        arrow_tip_shrink: Distance between the tip of the arrow and the centroid.
    """
    plotter = initialize_plotter(risk_obj, graph)
    try:
        # Nodes are grouped into a single list
        plotter.plot_sublabel(
            nodes=[
                "LSM1",
                "LSM2",
                "LSM3",
                "LSM4",
                "LSM5",
                "LSM6",
                "LSM7",
                "PAT1",
            ],
            label="LSM1-7-PAT1 Complex",
            radial_position=radial_position,
            scale=scale,
            offset=offset,
            font=font,
            fontsize=fontsize,
            fontcolor=fontcolor,
            fontalpha=font_alpha,
            arrow_linewidth=arrow_linewidth,
            arrow_color=arrow_color,
            arrow_alpha=arrow_alpha,
            arrow_style=arrow_style,
            arrow_base_shrink=arrow_base_shrink,
            arrow_tip_shrink=arrow_tip_shrink,
        )
        # Nodes are grouped into two lists
        plotter.plot_sublabel(
            nodes=[
                [
                    "LSM1",
                    "LSM2",
                    "LSM3",
                ],
                [
                    "LSM4",
                    "LSM5",
                    "LSM6",
                    "LSM7",
                    "PAT1",
                ],
            ],
            label="LSM1-7-PAT1 Complex",
            radial_position=radial_position,
            scale=scale,
            offset=offset,
            font=font,
            fontsize=fontsize,
            fontcolor=fontcolor,
            fontalpha=font_alpha,
            arrow_linewidth=arrow_linewidth,
            arrow_color=arrow_color,
            arrow_alpha=arrow_alpha,
            arrow_style=arrow_style,
            arrow_base_shrink=arrow_base_shrink,
            arrow_tip_shrink=arrow_tip_shrink,
        )
    finally:
        plt.close("all")


def test_plotter_savefig(risk_obj, graph, tmp_path):
    """
    Test that savefig creates a valid output image file.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object to be plotted.
        tmp_path: Temporary directory for saving the output image.
    """
    plotter = initialize_plotter(risk_obj, graph)
    output_path = tmp_path / "test_plot_output.png"
    try:
        plot_network(plotter)  # must create a figure first
        plotter.savefig(str(output_path), dpi=150)
        assert output_path.exists()
        assert output_path.stat().st_size > 0  # file isn't empty
    finally:
        plt.close("all")


def test_plotter_show(risk_obj, graph, monkeypatch):
    """
    Test that show() executes without raising exceptions.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object to be plotted.
        monkeypatch: Pytest fixture to patch the plt.show method.
    """
    plotter = initialize_plotter(risk_obj, graph)
    # Patch plt.show to prevent GUI rendering
    monkeypatch.setattr(plt, "show", lambda: None)
    try:
        plot_network(plotter)
        plotter.show()  # Just call it — no assertion needed
    finally:
        plt.close("all")


def test_plot_subnetwork_raises_for_missing_nodes(risk_obj, graph):
    """
    Test that plot_subnetwork raises a ValueError when no provided nodes exist.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object on which the subnetwork would be plotted.
    """
    plotter = initialize_plotter(risk_obj, graph)
    with pytest.raises(ValueError):
        plotter.plot_subnetwork(nodes=["__MISSING_NODE__"])  # no valid nodes
    plt.close("all")


def test_plot_subcontour_raises_for_single_node(risk_obj, graph):
    """
    Test that plot_subcontour raises a ValueError when provided a single valid node.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object on which the contour would be plotted.
    """
    plotter = initialize_plotter(risk_obj, graph)
    # Choose a known node label from the dataset.
    with pytest.raises(ValueError):
        plotter.plot_subcontour(nodes=["LSM1"])  # insufficient nodes
    plt.close("all")


def test_plot_sublabel_raises_for_single_node(risk_obj, graph):
    """
    Test that plot_sublabel raises a ValueError when provided a single valid node.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object on which the label would be plotted.
    """
    plotter = initialize_plotter(risk_obj, graph)
    with pytest.raises(ValueError):
        plotter.plot_sublabel(nodes=["LSM1"], label="Single Node")  # insufficient nodes
    plt.close("all")


def test_get_annotated_node_sizes_shape_and_values(risk_obj, graph):
    """
    Test get_annotated_node_sizes returns the correct shape and only the specified sizes.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object whose node sizes are computed.
    """
    plotter = initialize_plotter(risk_obj, graph)
    sizes = plotter.get_annotated_node_sizes(significant_size=123, nonsignificant_size=45)
    assert isinstance(sizes, np.ndarray)
    assert sizes.shape[0] == len(graph.network.nodes)
    unique_vals = set(np.unique(sizes).tolist())
    assert unique_vals.issubset({123, 45})
    plt.close("all")


def test_get_annotated_node_colors_shape(risk_obj, graph):
    """
    Test get_annotated_node_colors returns an RGBA array for each node.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object whose node colors are computed.
    """
    plotter = initialize_plotter(risk_obj, graph)
    colors = plotter.get_annotated_node_colors(alpha=0.8)
    assert isinstance(colors, np.ndarray)
    assert colors.shape == (len(graph.network.nodes), 4)
    assert np.all(colors >= 0.0) and np.all(colors <= 1.0)
    plt.close("all")


def test_get_annotated_label_and_contour_colors_length(risk_obj, graph):
    """
    Test get_annotated_label_colors and get_annotated_contour_colors return one RGBA color per domain.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object whose domain colors are computed.
    """
    plotter = initialize_plotter(risk_obj, graph)
    num_domains = len(graph.domain_id_to_node_ids_map)

    label_colors = plotter.get_annotated_label_colors()
    contour_colors = plotter.get_annotated_contour_colors()

    assert isinstance(label_colors, (list, tuple))
    assert isinstance(contour_colors, (list, tuple))
    assert len(label_colors) == num_domains
    assert len(contour_colors) == num_domains
    # Ensure RGBA-like structure
    assert all(len(c) == 4 for c in label_colors)
    assert all(len(c) == 4 for c in contour_colors)
    plt.close("all")


def test_validate_and_update_domain_suppresses_duplicate_auto_label(graph):
    """
    Test that _validate_and_update_domain rejects an auto-generated label that duplicates one already accepted.

    Args:
        graph: The graph object used to initialize the Labels instance.
    """
    # Domain IDs that exist in both maps (terms map supplies the label; node map proves they are real domains)
    domain_ids = [
        d for d in graph.domain_id_to_domain_terms_map if d in graph.domain_id_to_node_ids_map
    ]
    assert len(domain_ids) >= 2, "fixture must supply at least two domains"
    d0, d1 = domain_ids[0], domain_ids[1]

    shared_term = "shared duplicate term"
    saved_d0 = graph.domain_id_to_domain_terms_map[d0]
    saved_d1 = graph.domain_id_to_domain_terms_map[d1]
    graph.domain_id_to_domain_terms_map[d0] = shared_term
    graph.domain_id_to_domain_terms_map[d1] = shared_term

    _, ax = plt.subplots()
    labeler = Labels(graph=graph, ax=ax)

    dummy_centroid = np.array([0.0, 0.0])
    domain_id_to_centroid_map = {d0: dummy_centroid, d1: dummy_centroid}

    filtered_domain_terms = {}
    filtered_domain_centroids = {}
    valid_indices = []
    kwargs = dict(
        domain_id_to_centroid_map=domain_id_to_centroid_map,
        ids_to_labels=None,
        words_to_omit=None,
        min_label_lines=1,
        max_label_lines=int(1e6),
        min_chars_per_line=1,
        max_chars_per_line=int(1e6),
        filtered_domain_centroids=filtered_domain_centroids,
        filtered_domain_terms=filtered_domain_terms,
        valid_indices=valid_indices,
    )

    try:
        assert (
            labeler._validate_and_update_domain(
                domain_id=d0, domain_centroid=dummy_centroid, **kwargs
            )
            is True
        )
        assert (
            labeler._validate_and_update_domain(
                domain_id=d1, domain_centroid=dummy_centroid, **kwargs
            )
            is False
        )
        assert len(filtered_domain_terms) == 1
        assert len(filtered_domain_centroids) == 1
        assert len(valid_indices) == 1
        assert len(set(filtered_domain_terms.values())) == 1
    finally:
        graph.domain_id_to_domain_terms_map[d0] = saved_d0
        graph.domain_id_to_domain_terms_map[d1] = saved_d1
        plt.close("all")


def test_to_rgba_255_rgb():
    """Test that an integer RGB tuple in [0, 255] is normalized to [0, 1] RGBA."""
    result = to_rgba((255, 0, 0))
    np.testing.assert_allclose(result, [1.0, 0.0, 0.0, 1.0], atol=1e-6)


def test_to_rgba_255_rgba():
    """Test that an integer RGBA tuple in [0, 255] is normalized to [0, 1] RGBA."""
    result = to_rgba((0, 128, 255, 200))
    np.testing.assert_allclose(result, [0.0, 128 / 255, 1.0, 200 / 255], atol=1e-6)


def test_to_rgba_01_float_unchanged():
    """Test that a float RGB tuple already in [0, 1] is passed through without normalization."""
    result = to_rgba((0.5, 0.2, 0.8))
    np.testing.assert_allclose(result, [0.5, 0.2, 0.8, 1.0], atol=1e-6)


def test_to_rgba_255_alpha_override():
    """Test that the alpha parameter overrides the alpha channel when converting a 0-255 RGBA color."""
    result = to_rgba((255, 0, 0, 200), alpha=0.3)
    np.testing.assert_allclose(result[:3], [1.0, 0.0, 0.0], atol=1e-6)
    assert result[3] == pytest.approx(0.3)


def test_to_rgba_255_with_channel_one():
    """Test that a 0-255 RGB tuple containing a channel value of 1 is interpreted as 8-bit, not 0-1 float."""
    result = to_rgba((255, 1, 255))
    np.testing.assert_allclose(result, [1.0, 1 / 255, 1.0, 1.0], atol=1e-6)


def test_to_rgba_out_of_255_raises():
    """Test that a numeric color with a channel value exceeding 255 raises ValueError."""
    with pytest.raises(ValueError):
        to_rgba((0, 0, 300))


def test_to_rgba_float_out_of_range_raises():
    """Test that a float RGB color with a channel value above 1.0 raises ValueError."""
    with pytest.raises(ValueError):
        to_rgba((1.5, 0.5, 0.5))


def test_plot_contours_edge_color(risk_obj, graph):
    """
    Test that plot_contours accepts an edge_color argument without raising.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object on which contours will be plotted.
    """
    plotter = initialize_plotter(risk_obj, graph)
    plotter.plot_contours(edge_color="red")
    plt.close("all")


def test_plot_subcontour_edge_color(risk_obj, graph):
    """
    Test that plot_subcontour accepts an edge_color argument without raising.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object on which contours will be plotted.
    """
    plotter = initialize_plotter(risk_obj, graph)
    plotter.plot_subcontour(
        nodes=["LSM1", "LSM2", "LSM3", "LSM4", "LSM5", "LSM6", "LSM7", "PAT1"],
        edge_color="red",
    )
    plt.close("all")


def test_validate_and_update_domain_ids_to_labels_wraps_long_string(graph):
    """
    Test that a long ids_to_labels string is split across multiple lines according to max_chars_per_line.

    Args:
        graph: The graph object used to initialize the Labels instance.
    """
    domain_ids = [
        d for d in graph.domain_id_to_domain_terms_map if d in graph.domain_id_to_node_ids_map
    ]
    assert len(domain_ids) >= 1
    d0 = domain_ids[0]

    _, ax = plt.subplots()
    labeler = Labels(graph=graph, ax=ax)

    dummy_centroid = np.array([0.0, 0.0])
    filtered_domain_terms = {}
    filtered_domain_centroids = {}
    valid_indices = []

    try:
        result = labeler._validate_and_update_domain(
            domain_id=d0,
            domain_centroid=dummy_centroid,
            domain_id_to_centroid_map={d0: dummy_centroid},
            ids_to_labels={d0: "alpha beta gamma delta epsilon"},
            words_to_omit=None,
            min_label_lines=1,
            max_label_lines=int(1e6),
            min_chars_per_line=1,
            max_chars_per_line=7,  # "alpha" (5) fits; "alpha beta" (10) does not
            filtered_domain_centroids=filtered_domain_centroids,
            filtered_domain_terms=filtered_domain_terms,
            valid_indices=valid_indices,
        )
        assert result is True
        lines = filtered_domain_terms[d0].split(TERM_DELIMITER)
        assert len(lines) > 1
        assert all(len(line) <= 7 for line in lines)
    finally:
        plt.close("all")


def test_validate_and_update_domain_ids_to_labels_preserves_term_delimiter(graph):
    """
    Test that an ids_to_labels value containing TERM_DELIMITER is stored verbatim without re-wrapping.

    Args:
        graph: The graph object used to initialize the Labels instance.
    """
    domain_ids = [
        d for d in graph.domain_id_to_domain_terms_map if d in graph.domain_id_to_node_ids_map
    ]
    assert len(domain_ids) >= 1
    d0 = domain_ids[0]

    _, ax = plt.subplots()
    labeler = Labels(graph=graph, ax=ax)

    dummy_centroid = np.array([0.0, 0.0])
    filtered_domain_terms = {}
    filtered_domain_centroids = {}
    valid_indices = []

    label_with_delimiter = f"gene{TERM_DELIMITER}expression"

    try:
        result = labeler._validate_and_update_domain(
            domain_id=d0,
            domain_centroid=dummy_centroid,
            domain_id_to_centroid_map={d0: dummy_centroid},
            ids_to_labels={d0: label_with_delimiter},
            words_to_omit=None,
            min_label_lines=1,
            max_label_lines=int(1e6),
            min_chars_per_line=1,
            max_chars_per_line=int(1e6),
            filtered_domain_centroids=filtered_domain_centroids,
            filtered_domain_terms=filtered_domain_terms,
            valid_indices=valid_indices,
        )
        assert result is True
        assert filtered_domain_terms[d0] == label_with_delimiter
    finally:
        plt.close("all")


def test_min_chars_per_line_applies_without_words_to_omit(graph):
    """
    Test that min_chars_per_line drops short words even when no words_to_omit are given.

    Args:
        graph: The graph object used to initialize the Labels instance.
    """
    domain_id = next(iter(graph.domain_id_to_domain_terms_map))
    saved = graph.domain_id_to_domain_terms_map[domain_id]
    graph.domain_id_to_domain_terms_map[domain_id] = "ab abcdef abcd"
    _, ax = plt.subplots()
    labeler = Labels(graph=graph, ax=ax)

    try:
        processed = labeler._process_terms(
            domain_id=domain_id,
            words_to_omit=None,
            max_label_lines=int(1e6),
            min_chars_per_line=4,
            max_chars_per_line=int(1e6),
        )
        assert "ab " not in f"{processed} " and "abcdef" in processed and "abcd" in processed
    finally:
        graph.domain_id_to_domain_terms_map[domain_id] = saved
        plt.close("all")


def test_apply_str_transformation_upper(graph):
    """
    Test that _apply_str_transformation converts each label string to uppercase.

    Args:
        graph: The graph object used to initialize the Labels instance.
    """
    _, ax = plt.subplots()
    labeler = Labels(graph=graph, ax=ax)

    try:
        result = labeler._apply_str_transformation(
            words=["alpha beta", "gamma"], transformation="upper"
        )
        assert result == ["ALPHA BETA", "GAMMA"]
    finally:
        plt.close("all")


def test_apply_str_transformation_deduplicates_after_transform(graph):
    """
    Test that _apply_str_transformation removes duplicates that arise after case transformation.

    Args:
        graph: The graph object used to initialize the Labels instance.
    """
    _, ax = plt.subplots()
    labeler = Labels(graph=graph, ax=ax)

    try:
        result = labeler._apply_str_transformation(words=["alpha", "ALPHA"], transformation="upper")
        assert result == ["ALPHA"]
    finally:
        plt.close("all")


def test_get_annotated_node_colors_and_sizes_skip_pruned_nodes(risk_obj, graph):
    """
    Test that nodes pruned from display are drawn as non-significant.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object built with a display prune threshold.
    """
    plotter = initialize_plotter(risk_obj, graph)
    try:
        colors = plotter.get_annotated_node_colors(nonsignificant_color="white")
        sizes = plotter.get_annotated_node_sizes(significant_size=50, nonsignificant_size=25)

        assert graph.pruned_node_ids
        assert np.all(colors[graph.pruned_node_ids, :3] == 1.0)
        assert np.all(sizes[graph.pruned_node_ids] == 25)
    finally:
        plt.close("all")


def test_plot_with_fully_pruned_domain_skips_it(risk_obj, graph):
    """
    Test that a domain whose nodes are all pruned from display is not drawn or labeled.

    Args:
        risk_obj: The RISK object instance used for plotting.
        graph: The graph object built with a display prune threshold.
    """
    hidden_domain_id = next(iter(graph.domain_id_to_node_ids_map))
    hidden_graph = copy.copy(graph)
    hidden_graph.pruned_node_ids = list(graph.domain_id_to_node_ids_map[hidden_domain_id])
    plotter = initialize_plotter(risk_obj, hidden_graph)
    try:
        plotter.plot_contours()
        plotter.plot_labels(ids_to_keep=[hidden_domain_id], overlay_ids=True)
        drawn_text = {text.get_text() for text in plotter.ax.texts}

        assert hidden_domain_id not in hidden_graph.domain_id_to_displayed_node_ids_map
        assert str(hidden_domain_id) not in drawn_text
    finally:
        plt.close("all")


def perimeter_bounds(vertices):
    """
    Return the bounding box of polygon vertices.

    Args:
        vertices: Array of polygon vertices (x, y).

    Returns:
        tuple: (x_min, y_min, x_max, y_max).
    """
    return (*vertices.min(axis=0), *vertices.max(axis=0))
