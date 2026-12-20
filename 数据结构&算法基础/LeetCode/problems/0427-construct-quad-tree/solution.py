class Solution:
    def construct(self, grid):
        def build(i, j, size):
            if size == 1:
                return Node(bool(grid[i][j]), True, None, None, None, None)
            h = size >> 1
            a, b, c, d = (
                build(i, j, h),
                build(i, j + h, h),
                build(i + h, j, h),
                build(i + h, j + h, h),
            )
            if (
                a.isLeaf
                and b.isLeaf
                and c.isLeaf
                and d.isLeaf
                and a.val == b.val == c.val == d.val
            ):
                return a
            return Node(True, False, a, b, c, d)

        return build(0, 0, len(grid))
