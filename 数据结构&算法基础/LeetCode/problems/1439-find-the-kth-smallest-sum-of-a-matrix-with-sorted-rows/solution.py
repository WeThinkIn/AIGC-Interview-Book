from heapq import heapify, heappop, heappush


class Solution:
    def kthSmallest(self, mat, k):
        sums = [0]
        for row in mat:
            heap = [(x + row[0], i, 0) for i, x in enumerate(sums)]
            heapify(heap)
            merged = []
            while heap and len(merged) < k:
                v, i, j = heappop(heap)
                merged.append(v)
                if j + 1 < len(row):
                    heappush(heap, (sums[i] + row[j + 1], i, j + 1))
            sums = merged
        return sums[-1]
