from functools import cache


class Solution:
    def allPossibleFBT(self, n):
        if n % 2 == 0:
            return []

        @cache
        def shapes(size):
            if size == 1:
                return [None]
            return [
                (l, r)
                for m in range(1, size, 2)
                for l in shapes(m)
                for r in shapes(size - 1 - m)
            ]

        def build(shape):
            node = TreeNode(0)
            if shape is not None:
                node.left = build(shape[0])
                node.right = build(shape[1])
            return node

        return [build(s) for s in shapes(n)]
