from heapq import nsmallest, heappop, heappush


class Solution:
    def kSum(self, nums, k):
        best = sum(x for x in nums if x > 0)
        if k == 1:
            return best
        a = nsmallest(k - 1, map(abs, nums))
        heap = [(a[0], 0)]
        for _ in range(k - 1):
            loss, i = heappop(heap)
            if i + 1 < len(a):
                nxt = a[i + 1]
                heappush(heap, (loss + nxt, i + 1))
                heappush(heap, (loss - a[i] + nxt, i + 1))
        return best - loss
