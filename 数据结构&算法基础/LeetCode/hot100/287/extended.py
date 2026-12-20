class Solution:
    def findDuplicate(self, nums):
        n = len(nums) - 1
        candidate = sum(nums) - n * (n + 1) // 2
        if 1 <= candidate <= n and nums.count(candidate) > 1:
            return candidate
        slow = nums[0]
        fast = nums[slow]
        while slow != fast:
            slow = nums[slow]
            fast = nums[nums[fast]]
        entry = 0
        while entry != slow:
            entry, slow = nums[entry], nums[slow]
        return entry
