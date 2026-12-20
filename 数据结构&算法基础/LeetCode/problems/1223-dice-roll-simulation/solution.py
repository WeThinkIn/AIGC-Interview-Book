class Solution:
    def dieSimulator(self, n, rollMax):
        mod = 10**9 + 7
        size = max(rollMax) + 1
        total = [0] * size
        total[0] = 1
        ends = [[0] * 6 for _ in range(size)]
        for i in range(1, n + 1):
            cur = i % size
            prev = total[(i - 1) % size]
            for f, limit in enumerate(rollMax):
                j = i - limit - 1
                bad = 0 if j < 0 else total[j % size] - ends[j % size][f]
                ends[cur][f] = (prev - bad) % mod
            total[cur] = sum(ends[cur]) % mod
        return total[n % size]
