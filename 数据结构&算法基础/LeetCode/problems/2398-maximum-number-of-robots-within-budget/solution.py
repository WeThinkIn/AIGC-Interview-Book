from collections import deque


class Solution:
    def maximumRobots(self, chargeTimes, runningCosts, budget):
        q = deque()
        left = total = best = 0
        for i, x in enumerate(chargeTimes):
            while q and chargeTimes[q[-1]] <= x:
                q.pop()
            q.append(i)
            total += runningCosts[i]
            while q and chargeTimes[q[0]] + (i - left + 1) * total > budget:
                if q[0] == left:
                    q.popleft()
                total -= runningCosts[left]
                left += 1
            best = max(best, i - left + 1)
        return best
