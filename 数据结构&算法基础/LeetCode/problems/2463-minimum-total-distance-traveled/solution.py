from collections import deque


class Solution:
    def minimumTotalDistance(self, robot, factory):
        robot.sort()
        factory.sort()
        n = len(robot)
        dp = [0] + [float("inf")] * n
        for x, capacity in factory:
            window = deque([(0, 0)])
            prefix = 0
            nxt = [0] * (n + 1)
            for i, v in enumerate(robot, 1):
                prefix += abs(v - x)
                value = dp[i] - prefix
                while window and window[-1][1] >= value:
                    window.pop()
                window.append((i, value))
                while window[0][0] < i - capacity:
                    window.popleft()
                nxt[i] = window[0][1] + prefix
            dp = nxt
        return dp[n]
