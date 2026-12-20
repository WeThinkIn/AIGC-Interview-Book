class Solution:
    def beautifulSubarrays(self, nums):
        freq = {0: 1}
        s = ans = 0
        for x in nums:
            s ^= x
            c = freq.get(s, 0)
            ans += c
            freq[s] = c + 1
        return ans
