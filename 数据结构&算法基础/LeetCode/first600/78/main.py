class Solution:
    def subsets(self, nums):
        result = [[]]
        for x in nums:
            size = len(result)
            for i in range(size):
                result.append(result[i] + [x])
        return result
