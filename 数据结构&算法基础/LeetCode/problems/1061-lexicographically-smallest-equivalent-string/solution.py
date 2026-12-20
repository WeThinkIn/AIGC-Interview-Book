class Solution:
    def smallestEquivalentString(self, s1, s2, baseStr):
        parent = {c: c for c in "abcdefghijklmnopqrstuvwxyz"}

        def find(c):
            while c != parent[c]:
                parent[c] = parent[parent[c]]
                c = parent[c]
            return c

        for x, y in zip(s1, s2):
            a, b = find(x), find(y)
            if a > b:
                a, b = b, a
            parent[b] = a
        return "".join(find(c) for c in baseStr)
