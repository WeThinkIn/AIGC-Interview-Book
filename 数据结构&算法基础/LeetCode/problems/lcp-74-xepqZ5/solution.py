class Solution:
    def fieldOfGreatestBlessing(self, forceField):
        events, ys = [], set()
        for x, y, side in forceField:
            lo, hi = 2 * y - side, 2 * y + side
            ys.update((lo, hi))
            events.append((2 * x - side, -1, lo, hi))
            events.append((2 * x + side, 1, lo, hi))
        index = {x: i for i, x in enumerate(sorted(ys))}
        size = len(ys)
        best = [0] * (size * 4)
        lazy = [0] * (size * 4)

        def update(i, a, b, l, r, val):
            if l <= a and b <= r:
                lazy[i] += val
                best[i] += val
                return
            mid = (a + b) // 2
            if l <= mid:
                update(i * 2, a, mid, l, r, val)
            if r > mid:
                update(i * 2 + 1, mid + 1, b, l, r, val)
            best[i] = lazy[i] + max(best[i * 2], best[i * 2 + 1])

        answer = 0
        for _, kind, lo, hi in sorted(events):
            update(1, 0, size - 1, index[lo], index[hi], -kind)
            answer = max(answer, best[1])
        return answer
