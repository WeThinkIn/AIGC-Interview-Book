from heapq import heapify, heappop, heappush


class Solution:
    def supplyWagon(self, supplies):
        n = len(supplies)
        left = [i - 1 for i in range(n)]
        right = [i + 1 for i in range(n)]
        heap = [(supplies[i] + supplies[i + 1], i, i + 1) for i in range(n - 1)]
        heapify(heap)
        for _ in range(n - n // 2):
            while True:
                value, i, j = heappop(heap)
                if right[i] == j and supplies[i] + supplies[j] == value:
                    break
            supplies[i] = value
            a, b = left[i], right[j]
            right[i] = b
            right[j] = -1
            if a >= 0:
                heappush(heap, (supplies[a] + value, a, i))
            if b < n:
                left[b] = i
                heappush(heap, (value + supplies[b], i, b))
        out = []
        u = 0
        while u < n:
            out.append(supplies[u])
            u = right[u]
        return out
