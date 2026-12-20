from heapq import heappush, heappop


class Solution:
    def mincostToHireWorkers(self, quality, wage, k):
        team = []
        total = 0
        answer = float("inf")
        for ratio, q in sorted((w / q, q) for q, w in zip(quality, wage)):
            heappush(team, -q)
            total += q
            if len(team) > k:
                total += heappop(team)
            if len(team) == k:
                answer = min(answer, total * ratio)
        return answer
