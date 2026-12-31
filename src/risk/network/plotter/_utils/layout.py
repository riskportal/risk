"""
risk/network/plotter/_utils/layout
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""

from typing import Tuple

import numpy as np
from scipy.spatial import ConvexHull

FITTED_MARGIN = 0.04  # Distance of the fitted perimeter from the outermost nodes, as a share of the network radius
CORNER_STEPS = 24  # Points on the arc rounding each corner of the fitted perimeter


def calculate_bounding_box(
    node_coordinates: np.ndarray, radius_margin: float = 1.05
) -> Tuple[Tuple, float]:
    """
    Calculate the bounding box of the network based on node coordinates.

    Args:
        node_coordinates (np.ndarray): Array of node coordinates (x, y).
        radius_margin (float, optional): Margin factor to apply to the bounding box radius. Defaults to 1.05.

    Returns:
        Tuple[Tuple, float]: Center (x, y) and radius of the bounding box.
    """
    # Find minimum and maximum x, y coordinates
    x_min, y_min = np.min(node_coordinates, axis=0)
    x_max, y_max = np.max(node_coordinates, axis=0)
    # Calculate the center of the bounding box
    center = ((x_min + x_max) / 2, (y_min + y_max) / 2)
    # Calculate the radius of the bounding box, adjusted by the margin
    radius = max(x_max - x_min, y_max - y_min) / 2 * radius_margin
    return center, radius


def calculate_fitted_perimeter(
    node_coordinates: np.ndarray, margin_fraction: float = FITTED_MARGIN
) -> np.ndarray:
    """
    Calculate a perimeter that follows the network: the convex hull of the nodes, grown by a margin with rounded corners.

    The grown hull is the hull of a circle of the margin's radius drawn round every node, so the result
    closes round all nodes and needs no special case for few or collinear nodes.

    Args:
        node_coordinates (np.ndarray): Array of node coordinates (x, y).
        margin_fraction (float, optional): Margin as a share of the network radius. Defaults to 0.04.

    Returns:
        np.ndarray: Vertices (x, y) of the perimeter polygon, counterclockwise.
    """
    _, radius = calculate_bounding_box(node_coordinates, radius_margin=1.0)
    angles = np.linspace(0.0, 2 * np.pi, CORNER_STEPS, endpoint=False)
    circle = radius * margin_fraction * np.column_stack([np.cos(angles), np.sin(angles)])
    grown = (node_coordinates[:, np.newaxis, :] + circle).reshape(-1, 2)
    return grown[ConvexHull(grown).vertices]
