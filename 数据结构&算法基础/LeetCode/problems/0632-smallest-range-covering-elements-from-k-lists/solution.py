from heapq import heapify, heapreplace


class Solution:
    def smallestRange(self, nums):
        heap = [(row[0], i, 0) for i, row in enumerate(nums)]
        heapify(heap)
        high = max(row[0] for row in nums)
        left, right = heap[0][0], high
        while True:
            x, i, j = heap[0]
            if high - x < right - left:
                left, right = x, high
            if left == right or j + 1 == len(nums[i]):
                break
            y = nums[i][j + 1]
            high = max(high, y)
            heapreplace(heap, (y, i, j + 1))
        return [left, right]
