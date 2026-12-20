class Solution:
    def maxStudents(self, seats):
        m, n = len(seats), len(seats[0])
        adj = {}
        total = 0
        for i in range(m):
            for j in range(n):
                if seats[i][j] == "#":
                    continue
                total += 1
                if j % 2 == 0:
                    adj[i * n + j] = [
                        r * n + c
                        for r in (i - 1, i, i + 1)
                        for c in (j - 1, j + 1)
                        if 0 <= r < m and 0 <= c < n and seats[r][c] == "."
                    ]
        matched = {}

        def augment(u, seen):
            for v in adj[u]:
                if v in seen:
                    continue
                seen.add(v)
                if v not in matched or augment(matched[v], seen):
                    matched[v] = u
                    return True
            return False

        for u in adj:
            augment(u, set())
        return total - len(matched)
