"""Barnes-Hut tree code: O(N log N) forces for a long-range 1/r potential, in 2D."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Quad:
    """One node of the quadtree.

    A node is either a leaf holding at most one body, or internal with up to four
    children. Either way it stores the total mass and centre of mass of everything
    beneath it - that summary is what makes the approximation possible.
    """
    centre: np.ndarray
    half: float
    mass: float = 0.0
    com: np.ndarray = field(default_factory=lambda: np.zeros(2))
    children: list | None = None
    body: int | None = None


def _quadrant(node: Quad, p: np.ndarray) -> int:
    return (1 if p[0] > node.centre[0] else 0) | (2 if p[1] > node.centre[1] else 0)


def _child_node(node: Quad, index: int) -> Quad:
    h = node.half / 2.0
    offset = np.array([h if index & 1 else -h, h if index & 2 else -h])
    return Quad(centre=node.centre + offset, half=h)


def _insert(node: Quad, i: int, pos: np.ndarray, mass: np.ndarray, depth: int = 0) -> None:
    if node.mass == 0.0 and node.body is None and node.children is None:
        node.body, node.mass, node.com = i, mass[i], pos[i].copy()
        return

    if node.children is None:
        if depth > 48:                       # coincident points: stop subdividing
            node.com = (node.com * node.mass + pos[i] * mass[i]) / (node.mass + mass[i])
            node.mass += mass[i]
            return
        node.children = [None] * 4
        old = node.body
        node.body = None
        q = _quadrant(node, pos[old])
        node.children[q] = _child_node(node, q)
        _insert(node.children[q], old, pos, mass, depth + 1)

    node.com = (node.com * node.mass + pos[i] * mass[i]) / (node.mass + mass[i])
    node.mass += mass[i]
    q = _quadrant(node, pos[i])
    if node.children[q] is None:
        node.children[q] = _child_node(node, q)
    _insert(node.children[q], i, pos, mass, depth + 1)


def build_tree(pos: np.ndarray, mass: np.ndarray) -> Quad:
    """Build a quadtree over the given bodies."""
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    centre = 0.5 * (lo + hi)
    half = float(np.max(hi - lo)) * 0.5 + 1e-9
    root = Quad(centre=centre, half=half)
    for i in range(len(pos)):
        _insert(root, i, pos, mass)
    return root


def tree_size(node: Quad | None) -> int:
    """Number of nodes in the tree - a proxy for memory and build cost."""
    if node is None:
        return 0
    if node.children is None:
        return 1
    return 1 + sum(tree_size(c) for c in node.children)


def _accumulate(node: Quad | None, i: int, pos: np.ndarray, theta: float,
                softening: float, counter: list) -> np.ndarray:
    if node is None or node.mass == 0.0 or node.body == i:
        return np.zeros(2)

    d = node.com - pos[i]
    dist = float(np.sqrt(d @ d + softening * softening))

    # The opening criterion: if the node subtends a small enough angle, treat it as one body.
    if node.children is None or (2.0 * node.half) / dist < theta:
        counter[0] += 1
        return node.mass * d / dist ** 3

    return sum((_accumulate(c, i, pos, theta, softening, counter) for c in node.children),
               np.zeros(2))


def barnes_hut_forces(pos: np.ndarray, mass: np.ndarray, theta: float = 0.5,
                      softening: float = 1e-3, tree: Quad | None = None):
    """Accelerations from a 1/r^2 attraction, approximated by the tree.

    Returns (acc, interactions). theta is the opening angle: 0 is exact and O(N^2),
    larger is faster and less accurate. 0.5 is the usual compromise.
    """
    tree = build_tree(pos, mass) if tree is None else tree
    counter = [0]
    acc = np.array([_accumulate(tree, i, pos, theta, softening, counter)
                    for i in range(len(pos))])
    return acc, counter[0]


def direct_forces(pos: np.ndarray, mass: np.ndarray, softening: float = 1e-3):
    """Exact all-pairs accelerations, for checking the tree against."""
    d = pos[None, :, :] - pos[:, None, :]
    r2 = np.einsum("ijk,ijk->ij", d, d) + softening * softening
    np.fill_diagonal(r2, np.inf)
    inv3 = r2 ** -1.5
    return np.einsum("ij,j,ijk->ik", inv3, mass, d)
