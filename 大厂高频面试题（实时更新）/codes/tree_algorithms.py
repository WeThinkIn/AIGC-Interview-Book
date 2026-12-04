"""Identity-based trees; BST operations require unique totally ordered keys."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(eq=False)
class TreeNode:
    key: int
    left: TreeNode | None = None
    right: TreeNode | None = None


def lowest_common_ancestor(root, first, second):
    """O(n) auxiliary space; return None if either target identity is absent."""
    if root is None or first is None or second is None:
        return None
    parents, stack = {root: None}, [root]
    while stack:
        node = stack.pop()
        for child in (node.left, node.right):
            if child is not None:
                if child in parents:
                    raise ValueError("input contains a cycle or shared child")
                parents[child] = node
                stack.append(child)
    if first not in parents or second not in parents:
        return None
    ancestors = set()
    while first is not None:
        ancestors.add(first)
        first = parents[first]
    while second not in ancestors:
        second = parents[second]
    return second


def bst_neighbors(root, key):
    predecessor = successor = None
    node = root
    while node is not None and node.key != key:
        if key < node.key:
            successor, node = node, node.left
        else:
            predecessor, node = node, node.right
    if node is None:
        raise KeyError(key)
    if node.left is not None:
        predecessor = node.left
        while predecessor.right is not None:
            predecessor = predecessor.right
    if node.right is not None:
        successor = node.right
        while successor.left is not None:
            successor = successor.left
    return predecessor, successor


def bst_delete(root, key):
    """Return possibly changed root; two-child deletion copies successor key.

    No external identity-to-key guarantee and no parent pointers are maintained.
    Missing keys leave the tree unchanged.
    """
    parent, node = None, root
    while node is not None and node.key != key:
        parent = node
        node = node.left if key < node.key else node.right
    if node is None:
        return root
    if node.left is not None and node.right is not None:
        successor_parent, successor = node, node.right
        while successor.left is not None:
            successor_parent, successor = successor, successor.left
        node.key = successor.key
        parent, node = successor_parent, successor
    child = node.left if node.left is not None else node.right
    if parent is None:
        return child
    if parent.left is node:
        parent.left = child
    else:
        parent.right = child
    return root
