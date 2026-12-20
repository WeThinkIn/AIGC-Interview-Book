class Solution:
    def fallingSquares(self, positions):
        points = sorted({x for a, s in positions for x in (a, a + s)})
        rank = {x: i for i, x in enumerate(points)}
        n = len(points) - 1
        peak = [0] * (4 * n)
        tag = [0] * (4 * n)

        def push(p):
            if tag[p]:
                peak[2 * p] = peak[2 * p + 1] = tag[2 * p] = tag[2 * p + 1] = tag[p]
                tag[p] = 0

        def query(p, l, r, a, b):
            if a <= l and r <= b or tag[p]:
                return peak[p]
            m = (l + r) // 2
            value = 0
            if a < m:
                value = query(p * 2, l, m, a, b)
            if m < b:
                value = max(value, query(p * 2 + 1, m, r, a, b))
            return value

        def set_range(p, l, r, a, b, value):
            if a <= l and r <= b:
                peak[p] = tag[p] = value
                return
            push(p)
            m = (l + r) // 2
            if a < m:
                set_range(p * 2, l, m, a, b, value)
            if m < b:
                set_range(p * 2 + 1, m, r, a, b, value)
            peak[p] = max(peak[2 * p], peak[2 * p + 1])

        out = []
        for x, s in positions:
            a, b = rank[x], rank[x + s]
            height = query(1, 0, n, a, b) + s
            set_range(1, 0, n, a, b, height)
            out.append(peak[1])
        return out
