from collections import deque


class Solution:
    def slidingPuzzle(self, board):
        start = tuple(board[0] + board[1])
        goal = (1, 2, 3, 4, 5, 0)
        links = ((1, 3), (0, 2, 4), (1, 5), (0, 4), (1, 3, 5), (2, 4))
        q = deque([(start, start.index(0), 0)])
        seen = {start}
        while q:
            state, i, steps = q.popleft()
            if state == goal:
                return steps
            a = list(state)
            for j in links[i]:
                a[i], a[j] = a[j], a[i]
                nxt = tuple(a)
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, j, steps + 1))
                a[i], a[j] = a[j], a[i]
        return -1
