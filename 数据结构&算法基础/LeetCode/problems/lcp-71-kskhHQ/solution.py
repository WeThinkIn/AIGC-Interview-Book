class Solution:
    def reservoir(self, shape):
        h, w = len(shape), len(shape[0])
        outside = h * w * 2
        parent = list(range(outside + 1))

        def find(i):
            while i != parent[i]:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def join(i, j):
            a, b = find(i), find(j)
            if a != b:
                parent[max(a, b)] = min(a, b)

        trapped = []
        for i in range(h - 1, -1, -1):
            start = 2 * i * w
            right = outside
            for j, ch in enumerate(shape[i]):
                top = start + 2 * j
                bottom = top + 1
                if ch == ".":
                    join(top, bottom)
                join(bottom, top + 2 * w if i + 1 < h else outside)
                join(right, bottom if ch == "l" else top)
                right = top if ch == "l" else bottom
            join(right, outside)
            leak = find(outside)
            trapped.extend(p for p in range(start, start + 2 * w) if find(p) != leak)
        for j in range(w):
            join(2 * j, outside)
        leak = find(outside)
        return sum(find(i) == leak for i in trapped)
