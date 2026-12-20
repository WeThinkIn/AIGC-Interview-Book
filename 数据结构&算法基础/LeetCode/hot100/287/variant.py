class Solution:
    def findDuplicate(self, nums):
        anchor = 0
        probe = nums[0]
        power = period = 1
        while anchor != probe:
            if period == power:
                anchor = probe
                power *= 2
                period = 0
            probe = nums[probe]
            period += 1
        slow = fast = 0
        for _ in range(period):
            fast = nums[fast]
        while slow != fast:
            slow = nums[slow]
            fast = nums[fast]
        return slow
