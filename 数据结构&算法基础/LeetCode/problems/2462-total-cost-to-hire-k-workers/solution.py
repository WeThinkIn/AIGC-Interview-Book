from heapq import heapify, heappop, heappush


class Solution:
    def totalCost(self, costs, k, candidates):
        n = len(costs)
        c = candidates
        if 2 * c >= n:
            return sum(sorted(costs)[:k])
        left = costs[:c]
        right = costs[n - c :]
        heapify(left)
        heapify(right)
        i, j = c, n - c - 1
        total = 0
        for _ in range(k):
            if not right or left and left[0] <= right[0]:
                total += heappop(left)
                if i <= j:
                    heappush(left, costs[i])
                    i += 1
            else:
                total += heappop(right)
                if i <= j:
                    heappush(right, costs[j])
                    j -= 1
        return total
