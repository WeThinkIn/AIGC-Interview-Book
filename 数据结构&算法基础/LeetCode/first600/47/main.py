from collections import Counter


class Solution:
    def permuteUnique(self, nums: list[int]) -> list[list[int]]:
        left = Counter(nums)
        keys = tuple(left)
        path, result = [], []

        def visit():
            if len(path) == len(nums):
                result.append(path.copy())
                return
            for x in keys:
                if left[x]:
                    left[x] -= 1
                    path.append(x)
                    visit()
                    path.pop()
                    left[x] += 1

        visit()
        return result
