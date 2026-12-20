class Solution:
    def numSimilarGroups(self, strs):
        items = list(set(strs))
        n = len(items)
        parent = list(range(n))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        count = n
        for i, a in enumerate(items):
            for j in range(i):
                x, y = root(i), root(j)
                if x == y:
                    continue
                diff = 0
                for u, v in zip(a, items[j]):
                    if u != v:
                        diff += 1
                        if diff > 2:
                            break
                else:
                    parent[x] = y
                    count -= 1
        return count
