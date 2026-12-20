class Solution:
    def containsNearbyAlmostDuplicate(self, nums, k, t):
        if k == 0:
            return False
        width = t + 1
        buckets = {}
        for i, x in enumerate(nums):
            key = x // width
            if (
                key in buckets
                or abs(x - buckets.get(key - 1, x + width)) <= t
                or abs(x - buckets.get(key + 1, x + width)) <= t
            ):
                return True
            buckets[key] = x
            if i >= k:
                del buckets[nums[i - k] // width]
        return False
