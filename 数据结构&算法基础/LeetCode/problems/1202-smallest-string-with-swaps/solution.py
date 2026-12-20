from collections import defaultdict


class Solution:
    def smallestStringWithSwaps(self, s, pairs):
        n = len(s)
        p = list(range(n))
        size = [1] * n

        def root(x):
            while p[x] != x:
                p[x] = p[p[x]]
                x = p[x]
            return x

        for x, y in pairs:
            x, y = root(x), root(y)
            if x == y:
                continue
            if size[x] < size[y]:
                x, y = y, x
            p[y] = x
            size[x] += size[y]
        groups = defaultdict(list)
        for i, c in enumerate(s):
            groups[root(i)].append(c)
        for a in groups.values():
            a.sort(reverse=True)
        return "".join(groups[root(i)].pop() for i in range(n))
