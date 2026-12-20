from bisect import bisect_left, insort


class Solution:
    def medianSlidingWindow(self, nums, k):
        window = sorted(nums[:k])
        left = (k - 1) // 2
        right = k // 2
        ans = [(window[left] + window[right]) / 2]
        for i in range(k, len(nums)):
            window.pop(bisect_left(window, nums[i - k]))
            insort(window, nums[i])
            ans.append((window[left] + window[right]) / 2)
        return ans
