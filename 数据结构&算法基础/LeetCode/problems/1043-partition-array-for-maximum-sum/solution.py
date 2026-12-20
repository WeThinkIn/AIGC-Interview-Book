class Solution:
    def maxSumAfterPartitioning(self, arr, k):
        n = len(arr)
        d = [0] * (n + 1)
        for i in range(1, n + 1):
            value = 0
            best = 0
            for j in range(i - 1, max(-1, i - k - 1), -1):
                if arr[j] > value:
                    value = arr[j]
                score = d[j] + (i - j) * value
                if score > best:
                    best = score
            d[i] = best
        return d[n]
