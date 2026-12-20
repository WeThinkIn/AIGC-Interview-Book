class Solution:
    def snakesAndLadders(self, board):
        n = len(board)
        cells = [0]
        for i, row in enumerate(reversed(board)):
            cells.extend(reversed(row) if i % 2 else row)
        end = n * n
        dist = [-1] * (end + 1)
        dist[1] = 0
        q = [1]
        for u in q:
            for landing in range(u + 1, min(end, u + 6) + 1):
                v = landing if cells[landing] < 0 else cells[landing]
                if v == end:
                    return dist[u] + 1
                if dist[v] < 0:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return -1
