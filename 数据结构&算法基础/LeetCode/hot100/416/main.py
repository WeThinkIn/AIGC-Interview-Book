class Solution:
    def canPartition(self, nums):
        total = sum(nums)
        if total % 2:
            return False
        target = total // 2
        mask = (1 << (target + 1)) - 1
        reached = 1
        for x in nums:
            reached = (reached | (reached << x)) & mask
            if reached >> target:
                return True
        return False
