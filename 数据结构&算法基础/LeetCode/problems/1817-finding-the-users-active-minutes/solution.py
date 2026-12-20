from collections import defaultdict


class Solution:
    def findingUsersActiveMinutes(self, logs, k):
        minutes = defaultdict(set)
        for u, t in logs:
            minutes[u].add(t)
        ans = [0] * k
        for times in minutes.values():
            ans[len(times) - 1] += 1
        return ans
