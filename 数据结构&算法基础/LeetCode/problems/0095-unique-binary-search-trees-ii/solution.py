from functools import cache


class Solution:
    def generateTrees(self, n: int):
        @cache
        def shapes(size):
            if size == 0:
                return (None,)
            found = []
            for left in range(size):
                for a in shapes(left):
                    for b in shapes(size - 1 - left):
                        found.append((left, a, b))
            return tuple(found)

        def create(shape, start):
            if shape is None:
                return None
            count, a, b = shape
            value = start + count
            return TreeNode(value, create(a, start), create(b, value + 1))

        return [create(shape, 1) for shape in shapes(n)]
