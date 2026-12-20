from functools import cache


class Solution:
    def racecar(self, target):
        @cache
        def best(t):
            n = t.bit_length()
            full = (1 << n) - 1
            if full == t:
                return n
            answer = n + 1 + best(full - t)
            short = 1 << (n - 1)
            for j in range(n - 1):
                remain = t - short + (1 << j)
                if n + j + 1 + remain.bit_length() >= answer:
                    continue
                answer = min(answer, n + j + 1 + best(remain))
            return answer

        return best(target)
