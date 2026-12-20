from collections import Counter


class Solution:
    def beautifulSubsets(self, nums, k):
        freq = Counter(nums)
        ans = 1
        for v in freq:
            if v - k in freq:
                continue
            skip, take = 1, 0
            while v in freq:
                skip, take = skip + take, skip * ((1 << freq[v]) - 1)
                v += k
            ans *= skip + take
        return ans - 1
