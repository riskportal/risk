"""
risk/network/plotter/_utils/placement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""

from typing import Dict, List, Tuple

import numpy as np

SLIDE_STEP = 0.3  # Distance moved at a time, as a share of the label's smaller half-extent
MAX_OUTWARD_STEPS = 40  # Most steps a label is moved out to clear a node or label on its starting place


def slide_labels_inward(
    starts: Dict[int, np.ndarray],
    targets: Dict[int, np.ndarray],
    half_sizes: Dict[int, Tuple[float, float]],
    node_coordinates: np.ndarray,
) -> Dict[int, np.ndarray]:
    """
    Slide each label along the line to its target until it would touch a node or a label already settled.

    Labels closest to their targets go first, so labels farther out stop behind them. The order of the
    starts is kept, so lines from a ring of labels to their targets still do not cross. A label whose
    starting place is already taken is moved out, away from its target, to the first free place.

    Args:
        starts (Dict[int, np.ndarray]): Starting place (center) of each label, by domain.
        targets (Dict[int, np.ndarray]): Point each label's line ends at, by domain.
        half_sizes (Dict[int, Tuple[float, float]]): Half width and half height of each label's box,
            margin included, in data units.
        node_coordinates (np.ndarray): Array of node coordinates (x, y), treated as points.

    Returns:
        Dict[int, np.ndarray]: Final place (center) of each label, in the order of `starts`.
    """
    settled: List[np.ndarray] = []  # Boxes (x_min, y_min, x_max, y_max) of the labels already placed
    placed: Dict[int, np.ndarray] = {}
    distance_to_target = {
        domain: float(np.linalg.norm(targets[domain] - starts[domain])) for domain in starts
    }
    for domain in sorted(starts, key=lambda d: (distance_to_target[d], d)):
        half_width, half_height = half_sizes[domain]

        def is_blocked(place: np.ndarray) -> bool:
            box = _box_at(place, half_width, half_height)
            if any(_boxes_overlap(box, other) for other in settled):
                return True
            inside = (
                (node_coordinates[:, 0] > box[0])
                & (node_coordinates[:, 0] < box[2])
                & (node_coordinates[:, 1] > box[1])
                & (node_coordinates[:, 1] < box[3])
            )
            return bool(inside.any())

        place = starts[domain]
        length = distance_to_target[domain]
        step = SLIDE_STEP * min(half_width, half_height)
        # A blank label has no size, so it cannot be slid and stays at its start
        if length > 0 and step > 0:
            direction = (targets[domain] - starts[domain]) / length
            moved_out = 0
            while moved_out < MAX_OUTWARD_STEPS and is_blocked(place):
                moved_out += 1
                place = starts[domain] - direction * moved_out * step
            if moved_out == 0:
                walked = step
                while walked <= length:
                    candidate = starts[domain] + direction * walked
                    if is_blocked(candidate):
                        break
                    place = candidate
                    walked += step
        settled.append(_box_at(place, half_width, half_height))
        placed[domain] = place
    return {domain: placed[domain] for domain in starts}


def _box_at(place: np.ndarray, half_width: float, half_height: float) -> np.ndarray:
    """
    Build the box (x_min, y_min, x_max, y_max) of a label centered on a place.

    Args:
        place (np.ndarray): Center of the label.
        half_width (float): Half the label's width.
        half_height (float): Half the label's height.

    Returns:
        np.ndarray: The label's box.
    """
    return np.array(
        [place[0] - half_width, place[1] - half_height, place[0] + half_width, place[1] + half_height]
    )


def _boxes_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """
    Check whether two boxes (x_min, y_min, x_max, y_max) overlap; boxes that only share an edge do not.

    Args:
        a (np.ndarray): First box.
        b (np.ndarray): Second box.

    Returns:
        bool: True if the boxes overlap.
    """
    return bool(a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3])
