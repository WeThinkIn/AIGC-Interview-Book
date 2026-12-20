class Solution:
    def wardrobeFinishing(self, m, n, cnt):
        if n > m:
            m, n = n, m
        digits = [i // 10 + i % 10 for i in range(n)]
        state = [True] + [False] * (n - 1)
        total = 0
        for i in range(m):
            bound = cnt - i // 10 - i % 10
            for j, x in enumerate(digits):
                state[j] = x <= bound and (state[j] or (j > 0 and state[j - 1]))
                total += state[j]
        return total
