class Solution:
    def tilingRectangle(self, n, m):
        if n > m:
            n, m = m, n
        if n == m:
            return 1
        best = n * m
        seen = {}

        def place(h, used):
            nonlocal best
            if used >= best:
                return
            y = min(h)
            if y == m:
                best = used
                return
            key = min(h, h[::-1])
            if seen.get(key, best) <= used:
                return
            seen[key] = used
            i = h.index(y)
            end = i
            while end < n and h[end] == y and end - i < m - y:
                end += 1
            for size in range(end - i, 0, -1):
                after = h[:i] + (y + size,) * size + h[i + size :]
                place(after, used + 1)

        place((0,) * n, 0)
        return best
