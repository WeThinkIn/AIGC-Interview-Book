class Solution:
    def threeSumClosest(self, nums: list[int], target: int) -> int:
        nums.sort()
        best = sum(nums[:3])
        n = len(nums)
        for i in range(n - 2):
            if i and nums[i] == nums[i - 1]:
                continue
            x = nums[i]
            lower = x + nums[i + 1] + nums[i + 2]
            if lower >= target:
                return lower if lower - target < abs(best - target) else best
            upper = x + nums[-1] + nums[-2]
            if upper <= target:
                if target - upper < abs(best - target):
                    best = upper
                continue
            left, right = i + 1, n - 1
            while left < right:
                value = x + nums[left] + nums[right]
                if abs(value - target) < abs(best - target):
                    best = value
                if value < target:
                    left += 1
                elif value > target:
                    right -= 1
                else:
                    return value
        return best
