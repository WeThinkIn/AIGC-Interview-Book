from collections import deque


class Solution:
    def minimumJumps(self, forbidden, a, b, x):
        blocked = set(forbidden)
        high = max(max(forbidden) + a, x) + b
        seen = {(0, False)}
        q = deque([(0, False, 0)])
        while q:
            pos, back, dist = q.popleft()
            if pos == x:
                return dist
            for nxt, rev in ((pos + a, False), (pos - b, True)):
                if rev and back:
                    continue
                if 0 <= nxt <= high and nxt not in blocked and (nxt, rev) not in seen:
                    seen.add((nxt, rev))
                    q.append((nxt, rev, dist + 1))
        return -1
