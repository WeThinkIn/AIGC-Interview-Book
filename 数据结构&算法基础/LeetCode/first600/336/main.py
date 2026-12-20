class Solution:
    def palindromePairs(self, words):
        def pal_lengths(w):
            t = w + "#" + w[::-1]
            pi = [0] * len(t)
            j = 0
            for i in range(1, len(t)):
                while j and t[i] != t[j]:
                    j = pi[j - 1]
                if t[i] == t[j]:
                    j += 1
                pi[i] = j
            lengths = {0}
            while j:
                lengths.add(j)
                j = pi[j - 1]
            return lengths

        def scan(items, flip):
            edges = [{}]
            ends = [-1]
            for i, w in enumerate(items):
                pos = node = 0
                while pos < len(w):
                    edge = edges[node].get(w[pos])
                    if not edge:
                        break
                    label, start, end, child = edge
                    k = 1
                    while (
                        start + k < end
                        and pos + k < len(w)
                        and label[start + k] == w[pos + k]
                    ):
                        k += 1
                    if start + k < end:
                        mid = len(edges)
                        edges.append({label[start + k]: (label, start + k, end, child)})
                        ends.append(-1)
                        edges[node][w[pos]] = (label, start, start + k, mid)
                        child = mid
                    node = child
                    pos += k
                if pos < len(w):
                    leaf = len(edges)
                    edges.append({})
                    ends.append(i)
                    edges[node][w[pos]] = (w, pos, len(w), leaf)
                else:
                    ends[node] = i
            for i, w in enumerate(items):
                lengths = pal_lengths(w)
                rev = w[::-1]
                node = pos = 0
                while True:
                    j = ends[node]
                    if (
                        j >= 0
                        and j != i
                        and len(w) - pos in lengths
                        and (not flip or pos < len(w))
                    ):
                        output.append([i, j] if flip else [j, i])
                    if pos == len(w):
                        break
                    edge = edges[node].get(rev[pos])
                    if not edge:
                        break
                    label, start, end, child = edge
                    if pos + end - start > len(rev) or not rev.startswith(
                        label[start:end], pos
                    ):
                        break
                    pos += end - start
                    node = child

        output = []
        scan(words, False)
        scan([w[::-1] for w in words], True)
        return output
