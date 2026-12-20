from functools import lru_cache


class Solution:
    def getLengthOfOptimalCompression(self, s, k):
        n = len(s)

        @lru_cache(None)
        def cost(i, left):
            if n - i <= left:
                return 0
            best = cost(i + 1, left - 1) if left else n
            count = removed = width = 0
            for j in range(i, n):
                if s[j] == s[i]:
                    count += 1
                    if count in (1, 2, 10, 100):
                        width += 1
                    best = min(best, width + cost(j + 1, left - removed))
                else:
                    removed += 1
                    if removed > left:
                        break
            return best

        return cost(0, k)
