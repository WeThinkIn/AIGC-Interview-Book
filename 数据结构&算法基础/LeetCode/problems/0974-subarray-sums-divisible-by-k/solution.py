class Solution:
    def subarraysDivByK(self, nums, k):
        freq = [0] * k
        freq[0] = 1
        r = ans = 0
        for x in nums:
            r = (r + x) % k
            ans += freq[r]
            freq[r] += 1
        return ans
