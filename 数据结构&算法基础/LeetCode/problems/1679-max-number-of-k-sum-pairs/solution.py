from collections import Counter


class Solution:
    def maxOperations(self, nums, k):
        waiting = Counter()
        pairs = 0
        for x in nums:
            y = k - x
            if waiting[y]:
                waiting[y] -= 1
                pairs += 1
            else:
                waiting[x] += 1
        return pairs
