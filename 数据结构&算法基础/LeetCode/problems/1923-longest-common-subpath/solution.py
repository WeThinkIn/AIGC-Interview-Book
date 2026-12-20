class Solution:
    def longestCommonSubpath(self, n, paths):
        base = min(paths, key=len)
        go = [{}]
        link = [-1]
        length = [0]
        last = 0
        for x in base:
            cur = len(go)
            go.append({})
            length.append(length[last] + 1)
            link.append(0)
            p = last
            while p >= 0 and x not in go[p]:
                go[p][x] = cur
                p = link[p]
            if p >= 0:
                q = go[p][x]
                if length[p] + 1 == length[q]:
                    link[cur] = q
                else:
                    clone = len(go)
                    go.append(go[q].copy())
                    length.append(length[p] + 1)
                    link.append(link[q])
                    while p >= 0 and go[p].get(x) == q:
                        go[p][x] = clone
                        p = link[p]
                    link[cur] = link[q] = clone
            last = cur
        order = sorted(range(1, len(go)), key=length.__getitem__, reverse=True)
        best = length.copy()
        for path in paths:
            if path is base:
                continue
            match = [0] * len(go)
            v = h = 0
            for x in path:
                while v and x not in go[v]:
                    v = link[v]
                    h = length[v]
                if x in go[v]:
                    v = go[v][x]
                    h += 1
                    if h > match[v]:
                        match[v] = h
                else:
                    h = 0
            for v in order:
                p = link[v]
                z = min(match[v], length[p])
                if z > match[p]:
                    match[p] = z
                best[v] = min(best[v], match[v])
        return max(best)
