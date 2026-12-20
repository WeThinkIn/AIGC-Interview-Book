from functools import lru_cache


class Solution:
    def possiblyEquals(self, s1, s2):
        m, n = len(s1), len(s2)

        @lru_cache(None)
        def match(i, j, d):
            if i == m and j == n:
                return d == 0
            if d <= 0 and i < m and s1[i].isdigit():
                x = 0
                while i < m and s1[i].isdigit():
                    x = x * 10 + int(s1[i])
                    i += 1
                    if match(i, j, d + x):
                        return True
                return False
            if d >= 0 and j < n and s2[j].isdigit():
                x = 0
                while j < n and s2[j].isdigit():
                    x = x * 10 + int(s2[j])
                    j += 1
                    if match(i, j, d - x):
                        return True
                return False
            if d < 0:
                return i < m and match(i + 1, j, d + 1)
            if d > 0:
                return j < n and match(i, j + 1, d - 1)
            return i < m and j < n and s1[i] == s2[j] and match(i + 1, j + 1, 0)

        return match(0, 0, 0)
