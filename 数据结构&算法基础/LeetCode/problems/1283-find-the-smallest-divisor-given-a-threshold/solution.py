class Solution:
    def smallestDivisor(self, nums, threshold):
        lo = max(1, (sum(nums) + threshold - 1) // threshold)
        hi = max(nums)
        while lo < hi:
            d = (lo + hi) // 2
            total = 0
            for x in nums:
                total += (x - 1) // d + 1
                if total > threshold:
                    break
            if total <= threshold:
                hi = d
            else:
                lo = d + 1
        return lo
