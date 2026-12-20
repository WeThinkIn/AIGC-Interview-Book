class Solution:
    def minSubsequence(self, nums):
        freq = [0] * 101
        for x in nums:
            freq[x] += 1
        need = sum(nums) // 2 + 1
        result = []
        for x in range(100, 0, -1):
            if freq[x]:
                take = min(freq[x], (need + x - 1) // x)
                result.extend([x] * take)
                need -= take * x
                if need <= 0:
                    break
        return result
