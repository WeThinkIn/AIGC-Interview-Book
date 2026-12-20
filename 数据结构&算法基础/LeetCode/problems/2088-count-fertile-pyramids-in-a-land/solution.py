class Solution:
    def countPyramids(self, grid):
        def count(rows):
            prev = [0] * len(grid[0])
            ans = 0
            for row in rows:
                cur = row.copy()
                for j in range(1, len(row) - 1):
                    if row[j] and prev[j]:
                        h = min(prev[j - 1], prev[j + 1])
                        cur[j] += h
                        ans += h
                prev = cur
            return ans

        return count(grid) + count(reversed(grid))
