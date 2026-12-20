from functools import cache


class Solution:
    def uniquePathsIII(self, grid):
        ids = {
            (i, j): k
            for k, (i, j) in enumerate(
                (i, j)
                for i, row in enumerate(grid)
                for j, x in enumerate(row)
                if x != -1
            )
        }
        edges = [0] * len(ids)
        for (i, j), k in ids.items():
            if grid[i][j] == 1:
                start = k
            if grid[i][j] == 2:
                end = k
            for pos in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if pos in ids:
                    edges[k] |= 1 << ids[pos]

        @cache
        def count(u, left):
            if u == end:
                return int(left == 0)
            candidates = edges[u] & left
            total = 0
            while candidates:
                bit = candidates & -candidates
                total += count(bit.bit_length() - 1, left ^ bit)
                candidates ^= bit
            return total

        return count(start, ((1 << len(ids)) - 1) ^ (1 << start))
