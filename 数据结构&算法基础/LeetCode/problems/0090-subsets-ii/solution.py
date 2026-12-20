class Solution:
    def subsetsWithDup(self, nums: list[int]) -> list[list[int]]:
        nums.sort()
        answer = [[]]
        start = 0
        for i, value in enumerate(nums):
            old_size = len(answer)
            first = start if i and nums[i - 1] == value else 0
            for j in range(first, old_size):
                answer.append(answer[j] + [value])
            start = old_size
        return answer
