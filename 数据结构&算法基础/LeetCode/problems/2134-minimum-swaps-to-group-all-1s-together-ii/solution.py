class Solution:
    def minSwaps(self, nums):
        k = sum(nums)
        if k < 2 or k == len(nums):
            return 0
        count = sum(nums[i] for i in range(k))
        best = count
        left = 0
        for right in range(k, len(nums)):
            count += nums[right] - nums[left]
            left += 1
            if count > best:
                best = count
        for right in range(k - 1):
            count += nums[right] - nums[left]
            left += 1
            if count > best:
                best = count
        return k - best
