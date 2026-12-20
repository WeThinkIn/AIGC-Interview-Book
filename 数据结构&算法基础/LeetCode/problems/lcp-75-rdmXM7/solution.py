from collections import deque
from heapq import heappush, heappop


class Solution:
    def challengeOfTheKeeper(self, maze):
        n = len(maze)
        w = n + 2
        board = "#" * w + "".join("#" + row + "#" for row in maze) + "#" * w
        start, end = board.index("S"), board.index("T")
        inf = w * w
        dist = [inf] * len(board)
        dist[end] = 0
        todo = deque([end])
        while todo:
            p = todo.popleft()
            for q in (p - 1, p + 1, p - w, p + w):
                if board[q] != "#" and dist[q] == inf:
                    dist[q] = dist[p] + 1
                    todo.append(q)
        if dist[start] == inf:
            return -1
        visited = {start}
        heap = [(0, start)]
        while heap:
            cost, p = heappop(heap)
            if p == end:
                return cost
            for q in (p - 1, p + 1, p - w, p + w):
                if board[q] == "#" or q in visited:
                    continue
                visited.add(q)
                penalty = cost
                if q != end:
                    i, j = divmod(q, w)
                    for mirror in ((w - 1 - i) * w + j, i * w + w - 1 - j):
                        if board[mirror] != "#":
                            penalty = max(penalty, dist[mirror])
                if penalty < inf:
                    heappush(heap, (penalty, q))
        return -1
