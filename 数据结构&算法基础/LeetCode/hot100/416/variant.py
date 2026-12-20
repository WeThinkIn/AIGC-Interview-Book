from collections import Counter


class Solution:
    def canPartition(self, nums):
        total = sum(nums)
        if total & 1:
            return False
        target = total // 2
        if max(nums) > target:
            return False
        goal = 1 << target
        mask = (goal << 1) - 1
        reachable = 1
        for x, count in Counter(nums).items():
            group = 1
            while count:
                size = min(group, count)
                reachable |= (reachable << (size * x)) & mask
                if reachable & goal:
                    return True
                count -= size
                group *= 2
        return False
