class Solution:
    def maxSlidingWindow(self, nums, k):
        if k == 1:
            return nums[:]
        last = len(nums) - k
        if not last:
            return [max(nums)]
        result = [0] * (last + 1)
        for start in range(0, last + 1, k):
            end = start + k
            high = min(end - 1, last)
            peak = nums[end - 1]
            for i in range(end - 2, high - 1, -1):
                if nums[i] > peak:
                    peak = nums[i]
            result[high] = peak
            for i in range(high - 1, start - 1, -1):
                if nums[i] > peak:
                    peak = nums[i]
                result[i] = peak
            if high > start:
                peak = nums[end]
                for i in range(start + 1, high + 1):
                    x = nums[i + k - 1]
                    if x > peak:
                        peak = x
                    if peak > result[i]:
                        result[i] = peak
        return result
