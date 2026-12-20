from functools import lru_cache


class Solution:
    def numberOfPatterns(self, m, n):
        need = [[0] * 9 for _ in range(9)]
        for i in range(9):
            for j in range(9):
                if i != j and (i % 3 + j % 3) % 2 == 0 and (i // 3 + j // 3) % 2 == 0:
                    need[i][j] = 1 << ((i + j) // 2)

        @lru_cache(None)
        def extend(p, mask):
            size = mask.bit_count()
            ans = int(size >= m)
            if size < n:
                for j, bit in enumerate(need[p]):
                    if not mask >> j & 1 and mask & bit == bit:
                        ans += extend(j, mask | 1 << j)
            return ans

        return 4 * extend(0, 1) + 4 * extend(1, 2) + extend(4, 16)
