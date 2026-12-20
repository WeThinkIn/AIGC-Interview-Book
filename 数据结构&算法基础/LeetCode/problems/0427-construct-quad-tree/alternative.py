class Solution:
    def construct(self, grid):
        n = len(grid)
        pref = [[0] * (n + 1)]
        for row in grid:
            old = pref[-1]
            vals = [0]
            s = 0
            for j, x in enumerate(row, 1):
                s += x
                vals.append(old[j] + s)
            pref.append(vals)

        def build(i, j, w):
            total = pref[i + w][j + w] - pref[i][j + w] - pref[i + w][j] + pref[i][j]
            if total == 0 or total == w * w:
                return Node(bool(total), True, None, None, None, None)
            h = w // 2
            return Node(
                False,
                False,
                build(i, j, h),
                build(i, j + h, h),
                build(i + h, j, h),
                build(i + h, j + h, h),
            )

        return build(0, 0, n)
