class Solution:
    def rectangleArea(self, rectangles):
        events = []
        ys = set()
        for x1, y1, x2, y2 in rectangles:
            events.append((x1, 1, y1, y2))
            events.append((x2, -1, y1, y2))
            ys.update((y1, y2))
        ys = sorted(ys)
        rank = {v: i for i, v in enumerate(ys)}
        m = len(ys) - 1
        count = [0] * (4 * m)
        length = [0] * (4 * m)

        def change(p, l, r, a, b, delta):
            if a <= l and r <= b:
                count[p] += delta
            else:
                mid = (l + r) // 2
                if a < mid:
                    change(2 * p, l, mid, a, b, delta)
                if b > mid:
                    change(2 * p + 1, mid, r, a, b, delta)
            if count[p]:
                length[p] = ys[r] - ys[l]
            elif r - l == 1:
                length[p] = 0
            else:
                length[p] = length[2 * p] + length[2 * p + 1]

        area = prev = 0
        for x, delta, a, b in sorted(events):
            area += (x - prev) * length[1]
            change(1, 0, m, rank[a], rank[b], delta)
            prev = x
        return area % 1000000007
