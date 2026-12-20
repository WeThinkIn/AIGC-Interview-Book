from heapq import heapify, heapreplace


class Solution:
    def maxAverageRatio(self, classes, extraStudents):
        heap = [((p - t) / (t * (t + 1)), t, p) for p, t in classes if p < t]
        if not heap:
            return 1.0
        heapify(heap)
        for _ in range(extraStudents):
            _, t, p = heap[0]
            heapreplace(heap, ((p - t) / ((t + 1) * (t + 2)), t + 1, p + 1))
        return 1 - sum((t - p) / t for _, t, p in heap) / len(classes)
