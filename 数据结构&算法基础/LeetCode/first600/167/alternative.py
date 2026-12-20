from bisect import bisect_left, bisect_right


class Solution:
    def twoSum(self, numbers, target):
        i, j = 0, len(numbers) - 1
        while i < j:
            gap = target - numbers[i]
            if gap == numbers[j]:
                return [i + 1, j + 1]
            if gap < numbers[j]:
                j = bisect_right(numbers, gap, i + 1, j) - 1
            else:
                i = bisect_left(numbers, target - numbers[j], i + 1, j)
        return []
