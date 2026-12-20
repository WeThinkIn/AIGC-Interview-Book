class Solution:
    def construct(self, grid):
        rows = list(map(bytes, grid))

        def build(r, c, w):
            v = rows[r][c]
            if w > 1:
                for i in range(r, r + w):
                    if rows[i].count(v, c, c + w) != w:
                        k = w // 2
                        a = build(r, c, k)
                        b = build(r, c + k, k)
                        d = build(r + k, c, k)
                        e = build(r + k, c + k, k)
                        return Node(True, False, a, b, d, e)
            return Node(bool(v), True, None, None, None, None)

        return build(0, 0, len(rows))
