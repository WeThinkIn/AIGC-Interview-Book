class Solution:
    def longestGoodSubsequence(self, nums: list[int]) -> int:
        # 最小质数 2 已经能达到长度上界。
        return (len(nums) + 1) // 2
