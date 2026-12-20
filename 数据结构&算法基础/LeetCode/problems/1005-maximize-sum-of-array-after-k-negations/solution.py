class Solution:
    def largestSumAfterKNegations(self, nums, k):
        freq = [0] * 201
        total = 0
        low = 100
        for x in nums:
            freq[x + 100] += 1
            total += x
            if abs(x) < low:
                low = abs(x)
        for v in range(100, 0, -1):
            count = min(k, freq[100 - v])
            total += 2 * v * count
            k -= count
            if not k:
                break
        return total - 2 * low * (k % 2)
