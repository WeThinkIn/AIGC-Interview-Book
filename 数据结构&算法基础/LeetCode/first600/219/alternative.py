class Solution:
    def containsNearbyDuplicate(self, nums, k):
        if not k:
            return False
        last = {}
        for i, x in enumerate(nums):
            if i - last.get(x, -k - 1) <= k:
                return True
            last[x] = i
        return False
