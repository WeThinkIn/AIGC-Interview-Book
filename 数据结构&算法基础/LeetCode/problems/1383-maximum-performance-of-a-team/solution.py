from heapq import heappush, heappushpop


class Solution:
    def maxPerformance(self, n, speed, efficiency, k):
        speeds = []
        total = best = 0
        for e, x in sorted(zip(efficiency, speed), reverse=True):
            if len(speeds) < k:
                heappush(speeds, x)
                total += x
            else:
                total += x - heappushpop(speeds, x)
            best = max(best, total * e)
        return best % 1000000007
