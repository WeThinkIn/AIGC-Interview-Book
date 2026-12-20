from heapq import heapify, heapreplace


class Solution:
    def minimumDeviation(self, nums):
        heap = [-x if x % 2 == 0 else -2 * x for x in nums]
        heapify(heap)
        low = -max(heap)
        best = -heap[0] - low
        while heap[0] % 2 == 0:
            v = -heap[0] // 2
            heapreplace(heap, -v)
            if v < low:
                low = v
            best = min(best, -heap[0] - low)
        return best
