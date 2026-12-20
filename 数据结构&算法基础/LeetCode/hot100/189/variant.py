class Solution:
    def rotate(self, nums: list[int], k: int) -> None:
        k %= len(nums)
        if k:
            nums[:] = nums[-k:] + nums[:-k]
