class Solution:
    def minCost(self, nums, k):
        n = len(nums)
        last = [-1] * n
        prev = [-1] * n
        inf = n * (k + 1) + 1
        low = [inf] * (4 * n)
        tag = [0] * (4 * n)

        def add(a, b, v, i=1, l=0, r=n - 1):
            if a <= l and r <= b:
                low[i] += v
                tag[i] += v
                return
            m = (l + r) // 2
            if a <= m:
                add(a, b, v, i * 2, l, m)
            if b > m:
                add(a, b, v, i * 2 + 1, m + 1, r)
            low[i] = tag[i] + min(low[i * 2], low[i * 2 + 1])

        best = 0
        for j, x in enumerate(nums):
            add(j, j, best + k - inf)
            if last[x] >= 0:
                add(prev[x] + 1, last[x], 2)
            if prev[x] >= 0:
                add(0, prev[x], 1)
            prev[x], last[x] = last[x], j
            best = low[1]
        return best
