class Solution:
    def sumOddLengthSubarrays(self, arr):
        n = len(arr)
        return sum(x * (((i + 1) * (n - i) + 1) // 2) for i, x in enumerate(arr))
