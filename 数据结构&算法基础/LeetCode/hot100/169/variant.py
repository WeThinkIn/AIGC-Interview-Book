class Solution:
    def majorityElement(self, nums):
        first = nums[0]
        if nums.count(first) > len(nums) // 2:
            return first
        candidate = first
        count = 0
        for v in nums:
            if count == 0:
                candidate = v
                count = 1
            elif v == candidate:
                count += 1
            else:
                count -= 1
        return candidate
