class Solution:
    def threeSumClosest(self, nums: list[int], target: int) -> int:
        nums.sort()
        best = nums[0] + nums[1] + nums[2]
        gap = abs(target - best)
        for k in range(len(nums) - 1, 1, -1):
            if k + 1 < len(nums) and nums[k] == nums[k + 1]:
                continue
            x = nums[k]
            if x + nums[k - 1] + nums[k - 2] <= target:
                val = x + nums[k - 1] + nums[k - 2]
                return val if target - val < gap else best
            if x + nums[0] + nums[1] >= target:
                val = x + nums[0] + nums[1]
                if val - target < gap:
                    best, gap = val, val - target
                continue
            goal = target - x
            i, j = 0, k - 1
            while i < j:
                diff = nums[i] + nums[j] - goal
                if diff == 0:
                    return target
                if abs(diff) < gap:
                    best, gap = target + diff, abs(diff)
                if diff < 0:
                    i += 1
                else:
                    j -= 1
        return best
