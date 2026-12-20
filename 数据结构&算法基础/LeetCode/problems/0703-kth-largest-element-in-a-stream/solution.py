from heapq import heapify, heappush, heapreplace


class KthLargest:
    def __init__(self, k, nums):
        self.k = k
        self.top = nums[:k]
        heapify(self.top)
        for i in range(k, len(nums)):
            if nums[i] > self.top[0]:
                heapreplace(self.top, nums[i])

    def add(self, val):
        heap = self.top
        if len(heap) < self.k:
            heappush(heap, val)
        elif val > heap[0]:
            heapreplace(heap, val)
        return heap[0]
