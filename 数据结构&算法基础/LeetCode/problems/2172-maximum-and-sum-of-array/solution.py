class Solution:
    def maximumANDSum(self, nums, numSlots):
        n = len(nums)
        m = 2 * numSlots
        u = [0] * (n + 1)
        v = [0] * (m + 1)
        match = [0] * (m + 1)
        prev = [0] * (m + 1)
        for i in range(1, n + 1):
            match[0] = i
            j = 0
            dist = [float("inf")] * (m + 1)
            used = [False] * (m + 1)
            while match[j]:
                used[j] = True
                p = match[j]
                x = nums[p - 1]
                delta = float("inf")
                for c in range(1, m + 1):
                    if used[c]:
                        continue
                    cost = 15 - (x & ((c + 1) // 2)) - u[p] - v[c]
                    if cost < dist[c]:
                        dist[c] = cost
                        prev[c] = j
                    if dist[c] < delta:
                        delta = dist[c]
                        column = c
                for c in range(m + 1):
                    if used[c]:
                        u[match[c]] += delta
                        v[c] -= delta
                    else:
                        dist[c] -= delta
                j = column
            while j:
                k = prev[j]
                match[j] = match[k]
                j = k
        return 15 * n + v[0]
