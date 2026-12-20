class Solution:
    def isPrintable(self, targetGrid):
        box = {}
        for i, row in enumerate(targetGrid):
            for j, c in enumerate(row):
                z = box.setdefault(c, [i, j, i, j])
                z[1] = min(j, z[1])
                z[2] = i
                z[3] = max(j, z[3])
        after = {}
        incoming = {c: 0 for c in box}
        for c, (x, y, u, v) in box.items():
            group = {
                targetGrid[i][j] for i in range(x, u + 1) for j in range(y, v + 1)
            } - {c}
            after[c] = group
            for z in group:
                incoming[z] += 1
        q = [x for x, k in incoming.items() if not k]
        for x in q:
            for y in after[x]:
                incoming[y] -= 1
                if not incoming[y]:
                    q.append(y)
        return len(q) == len(box)
