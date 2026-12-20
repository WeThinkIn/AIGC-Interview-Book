class Solution:
    def findKthLargest(self, nums: list[int], k: int) -> int:
        low, high = min(nums), max(nums)
        if k == 1:
            return high
        if k == len(nums):
            return low

        span = high - low + 1
        if span > 64 * len(nums):
            # 值域稀疏时，找出至少有 k 个数不小于它的最大整数。
            while low < high:
                mid = (low + high + 1) // 2
                if sum(value >= mid for value in nums) >= k:
                    low = mid
                else:
                    high = mid - 1
            return low

        counts = [0] * span
        for value in nums:
            counts[value - low] += 1
        for offset in range(span - 1, -1, -1):
            k -= counts[offset]
            if k <= 0:
                return low + offset
