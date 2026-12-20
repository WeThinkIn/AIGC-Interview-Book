class Solution:
    def domino(self, n: int, m: int, broken: list[list[int]]) -> int:
        blocked = {r * m + c for r, c in broken}
        edges = {}
        for r in range(n):
            for c in range(r & 1, m, 2):
                u = r * m + c
                if u not in blocked:
                    edges[u] = [
                        x * m + y
                        for x, y in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                        if 0 <= x < n and 0 <= y < m and x * m + y not in blocked
                    ]
        matched = [-1] * (n * m)
        seen = [-1] * (n * m)

        def extend(u, stamp):
            for v in edges[u]:
                if seen[v] != stamp:
                    seen[v] = stamp
                    if matched[v] == -1 or extend(matched[v], stamp):
                        matched[v] = u
                        return True
            return False

        return sum(extend(u, u) for u in edges)
