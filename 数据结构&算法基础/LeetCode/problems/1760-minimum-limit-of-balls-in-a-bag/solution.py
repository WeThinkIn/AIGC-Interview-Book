class Solution:
    def minimumSize(self, nums, maxOperations):
        lo = max(
            1,
            (sum(nums) + len(nums) + maxOperations - 1) // (len(nums) + maxOperations),
        )
        hi = max(nums)
        while lo < hi:
            mid = (lo + hi) // 2
            if sum((x - 1) // mid for x in nums) > maxOperations:
                lo = mid + 1
            else:
                hi = mid
        return lo
