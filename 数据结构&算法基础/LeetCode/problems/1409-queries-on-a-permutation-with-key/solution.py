class Solution:
    def processQueries(self, queries, m):
        q = len(queries)
        size = q + m
        tree = [0] * (size + 1)
        place = [q + i for i in range(m + 1)]

        def add(i, change):
            while i <= size:
                tree[i] += change
                i += i & -i

        for i in range(q + 1, size + 1):
            tree[i] = (i & -i) if i - (i & -i) >= q else i - q
        out = []
        for front, x in zip(range(q, 0, -1), queries):
            i = place[x] - 1
            count = 0
            while i:
                count += tree[i]
                i -= i & -i
            out.append(count)
            add(place[x], -1)
            place[x] = front
            add(front, 1)
        return out
