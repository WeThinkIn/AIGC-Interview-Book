class Solution:
    def numOfSubarrays(self, arr):
        odd = 0
        p = 0
        for x in arr:
            p ^= x & 1
            odd += p
        return odd * (len(arr) + 1 - odd) % 1000000007
