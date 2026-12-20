from functools import cache


class Solution:
    def isScramble(self, s1: str, s2: str) -> bool:
        if s1 == s2:
            return True
        if sorted(s1) != sorted(s2):
            return False

        @cache
        def possible(i, j, size):
            if s1[i : i + size] == s2[j : j + size]:
                return True
            normal, swapped = [0] * 26, [0] * 26
            for k in range(1, size):
                x = ord(s1[i + k - 1]) - 97
                normal[x] += 1
                swapped[x] += 1
                normal[ord(s2[j + k - 1]) - 97] -= 1
                swapped[ord(s2[j + size - k]) - 97] -= 1
                if (
                    not any(normal)
                    and possible(i, j, k)
                    and possible(i + k, j + k, size - k)
                ):
                    return True
                if (
                    not any(swapped)
                    and possible(i, j + size - k, k)
                    and possible(i + k, j, size - k)
                ):
                    return True
            return False

        return possible(0, 0, len(s1))
