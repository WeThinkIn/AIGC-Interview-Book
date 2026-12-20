from heapq import heappush, heappop, heapify


class Solution:
    def medianSlidingWindow(self, nums, k):
        low, high = [], []
        where = [False] * k
        size = 0
        answer = []

        def prune(heap, bound):
            while heap and heap[0][1] < bound:
                heappop(heap)

        for i, x in enumerate(nums):
            first = i - k + 1
            if i >= k:
                size -= where[i % k]
                prune(low, first)
                prune(high, first)
            if not low or x >= -low[0][0]:
                heappush(high, (x, i))
                where[i % k] = False
            else:
                heappush(low, (-x, i))
                size += 1
                where[i % k] = True
            target = (min(i + 1, k) + 1) // 2
            while size < target:
                v, j = heappop(high)
                heappush(low, (-v, j))
                where[j % k] = True
                size += 1
                prune(high, first)
            while size > target:
                v, j = heappop(low)
                heappush(high, (-v, j))
                where[j % k] = False
                size -= 1
                prune(low, first)
            if i + 1 >= k:
                answer.append(-low[0][0] if k % 2 else (high[0][0] - low[0][0]) / 2)
            if len(low) + len(high) > 3 * k:
                low[:] = [p for p in low if p[1] >= first]
                high[:] = [p for p in high if p[1] >= first]
                heapify(low)
                heapify(high)
        return answer
