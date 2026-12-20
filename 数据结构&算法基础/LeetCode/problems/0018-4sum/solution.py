class Solution:
    def fourSum(self, nums: list[int], target: int) -> list[list[int]]:
        nums.sort()
        n = len(nums)
        answer = []
        for i in range(n - 3):
            a = nums[i]
            if i and nums[i - 1] == a:
                continue
            if a + nums[i + 1] + nums[i + 2] + nums[i + 3] > target:
                break
            if a + nums[-1] + nums[-2] + nums[-3] < target:
                continue
            for j in range(i + 1, n - 2):
                b = nums[j]
                if j > i + 1 and nums[j - 1] == b:
                    continue
                remaining = target - a - b
                if nums[j + 1] + nums[j + 2] > remaining:
                    break
                if nums[-1] + nums[-2] < remaining:
                    continue
                lo, hi = j + 1, n - 1
                while lo < hi:
                    value = nums[lo] + nums[hi]
                    if value < remaining:
                        lo += 1
                    elif value > remaining:
                        hi -= 1
                    else:
                        x, y = nums[lo], nums[hi]
                        answer.append([a, b, x, y])
                        while lo < hi and nums[lo] == x:
                            lo += 1
                        while lo < hi and nums[hi] == y:
                            hi -= 1
        return answer
