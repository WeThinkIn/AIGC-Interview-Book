class Solution:
    def containsNearbyDuplicate(self, nums, k):
        if k == 0:
            return False
        window = set()
        for i, x in enumerate(nums):
            if x in window:
                return True
            window.add(x)
            if i >= k:
                window.remove(nums[i - k])
        return False
