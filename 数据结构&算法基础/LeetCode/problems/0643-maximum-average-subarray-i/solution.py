from itertools import islice


class Solution:
    def findMaxAverage(self, nums, k):
        total = best = sum(islice(nums, k))
        for i in range(k, len(nums)):
            total += nums[i] - nums[i - k]
            if total > best:
                best = total
        return best / k
