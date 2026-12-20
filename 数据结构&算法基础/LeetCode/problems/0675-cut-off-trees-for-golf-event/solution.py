from collections import deque


class Solution:
    def cutOffTree(self, forest):
        m, n = len(forest), len(forest[0])
        trees = sorted(
            (v, i, j)
            for i, row in enumerate(forest)
            for j, v in enumerate(row)
            if v > 1
        )
        if not forest[0][0]:
            return -1 if trees else 0
        moves = [[] for _ in range(m * n)]
        for i, row in enumerate(forest):
            for j, v in enumerate(row):
                if v:
                    at = i * n + j
                    if i and forest[i - 1][j]:
                        moves[at].append(at - n)
                        moves[at - n].append(at)
                    if j and row[j - 1]:
                        moves[at].append(at - 1)
                        moves[at - 1].append(at)
        seen = [0] * (m * n)
        start = total = 0
        for stamp, (_, x, y) in enumerate(trees, 1):
            target = x * n + y
            if start == target:
                continue
            q = deque([start])
            seen[start] = stamp
            dist = 0
            found = False
            while q and not found:
                dist += 1
                for _ in range(len(q)):
                    for u in moves[q.popleft()]:
                        if u == target:
                            found = True
                            break
                        if seen[u] != stamp:
                            seen[u] = stamp
                            q.append(u)
                    if found:
                        break
            if not found:
                return -1
            start = target
            total += dist
        return total
