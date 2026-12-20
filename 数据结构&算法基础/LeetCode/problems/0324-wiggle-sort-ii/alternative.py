class Solution:
    def wiggleSort(self, nums):
        a = sorted(nums, reverse=True)
        p = len(nums) // 2
        nums[1::2] = a[:p]
        nums[::2] = a[p:]
