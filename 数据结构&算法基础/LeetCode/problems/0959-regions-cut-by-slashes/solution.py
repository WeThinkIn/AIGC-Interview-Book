class Solution:
    def regionsBySlashes(self, grid):
        n = len(grid)
        k = n + 1
        p = list(range(k * k))

        def find(i):
            while p[i] != i:
                p[i] = p[p[i]]
                i = p[i]
            return i

        for i in range(k):
            p[i] = p[n * k + i] = p[i * k] = p[i * k + n] = 0
        ans = 1
        for i, row in enumerate(grid):
            for j, c in enumerate(row):
                if c == " ":
                    continue
                pos = i * k + j
                if c == "/":
                    a, b = pos + 1, pos + k
                else:
                    a, b = pos, pos + k + 1
                a, b = find(a), find(b)
                if a == b:
                    ans += 1
                else:
                    p[a] = b
        return ans
