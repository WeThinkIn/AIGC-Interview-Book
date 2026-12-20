from collections import deque


class Solution:
    def minimumTime(self, n, relations, time):
        adj = [[] for _ in time]
        ind = [0] * n
        for a, b in relations:
            adj[a - 1].append(b - 1)
            ind[b - 1] += 1
        q = deque(i for i, d in enumerate(ind) if d == 0)
        finish = time.copy()
        while q:
            i = q.popleft()
            for j in adj[i]:
                finish[j] = max(finish[j], finish[i] + time[j])
                ind[j] -= 1
                if not ind[j]:
                    q.append(j)
        return max(finish)
