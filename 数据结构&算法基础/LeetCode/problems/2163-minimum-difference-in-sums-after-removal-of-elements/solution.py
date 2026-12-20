from heapq import heapify, heapreplace


class Solution:
    def minimumDifference(self, nums):
        n = len(nums) // 3
        small = [-x for x in nums[:n]]
        heapify(small)
        total = -sum(small)
        left = [total]
        for i in range(n, 2 * n):
            x = nums[i]
            if x < -small[0]:
                total += x + heapreplace(small, -x)
            left.append(total)
        large = nums[2 * n :]
        heapify(large)
        total = sum(large)
        best = left[n] - total
        for i in range(2 * n - 1, n - 1, -1):
            x = nums[i]
            if x > large[0]:
                total += x - heapreplace(large, x)
            best = min(best, left[i - n] - total)
        return best
