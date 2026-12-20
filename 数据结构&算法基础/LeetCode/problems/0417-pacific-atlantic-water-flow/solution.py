class Solution:
    def pacificAtlantic(self, heights):
        m, n = len(heights), len(heights[0])

        def reach(stack):
            seen = set(stack)
            while stack:
                i, j = stack.pop()
                for x, y in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if (
                        0 <= x < m
                        and 0 <= y < n
                        and (x, y) not in seen
                        and heights[x][y] >= heights[i][j]
                    ):
                        seen.add((x, y))
                        stack.append((x, y))
            return seen

        a = reach([(0, j) for j in range(n)] + [(i, 0) for i in range(1, m)])
        b = reach([(m - 1, j) for j in range(n)] + [(i, n - 1) for i in range(m - 1)])
        return [[x, y] for x, y in a & b]
