class Solution:
    def alienOrder(self, words):
        g = {c: set() for w in words for c in w}
        deg = {c: 0 for c in g}
        for a, b in zip(words, words[1:]):
            for x, y in zip(a, b):
                if x == y:
                    continue
                if y not in g[x]:
                    g[x].add(y)
                    deg[y] += 1
                break
            else:
                if len(a) > len(b):
                    return ""
        q = [c for c in deg if not deg[c]]
        for x in q:
            for y in g[x]:
                deg[y] -= 1
                if not deg[y]:
                    q.append(y)
        return "".join(q) if len(q) == len(g) else ""
