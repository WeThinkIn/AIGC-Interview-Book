from heapq import nlargest
from collections import Counter


class Solution:
    def maxSubsequence(self, nums, k):
        need = Counter(nlargest(k, nums))
        ans = []
        for v in nums:
            if need[v]:
                ans.append(v)
                need[v] -= 1
                if len(ans) == k:
                    break
        return ans
