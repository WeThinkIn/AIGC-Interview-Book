class Solution:
    def longestDupSubstring(self, s):
        edges = [{}]
        link = [-1]
        length = [0]
        end = [-1]
        count = [0]
        last = 0
        for i, c in enumerate(s):
            cur = len(edges)
            edges.append({})
            length.append(length[last] + 1)
            link.append(0)
            end.append(i)
            count.append(1)
            p = last
            while p >= 0 and c not in edges[p]:
                edges[p][c] = cur
                p = link[p]
            if p >= 0:
                q = edges[p][c]
                if length[q] == length[p] + 1:
                    link[cur] = q
                else:
                    clone = len(edges)
                    edges.append(edges[q].copy())
                    length.append(length[p] + 1)
                    link.append(link[q])
                    count.append(0)
                    end.append(end[q])
                    while p >= 0 and edges[p].get(c) == q:
                        edges[p][c] = clone
                        p = link[p]
                    link[cur] = link[q] = clone
            last = cur
        buckets = [[] for _ in range(len(s) + 1)]
        for i, v in enumerate(length):
            buckets[v].append(i)
        for k in range(len(s), 0, -1):
            for u in buckets[k]:
                if count[u] > 1:
                    return s[end[u] + 1 - k : end[u] + 1]
                count[link[u]] += count[u]
        return ""
