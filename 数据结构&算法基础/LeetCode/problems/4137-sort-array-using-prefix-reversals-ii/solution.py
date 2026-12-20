from heapq import heappop, heappush


class Solution:
    def sortArray(self, nums: list[int], pre: list[int], cost: list[int]) -> int:
        goal = bytes(range(len(nums)))
        start = bytes(nums)
        moves = [(p, c) for p, c in zip(pre, cost) if p > 1]
        fixed = max(pre)
        if start[fixed:] != goal[fixed:]:
            return -1
        distance = {start: 0}
        queue = [(0, start)]
        while queue:
            total, state = heappop(queue)
            if total != distance[state]:
                continue
            if state == goal:
                return total
            for p, price in moves:
                child = state[p - 1 :: -1] + state[p:]
                updated = total + price
                if updated < distance.get(child, 10**18):
                    distance[child] = updated
                    heappush(queue, (updated, child))
        return -1
