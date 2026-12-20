from collections import Counter


class Solution:
    def deleteDuplicateFolder(self, paths):
        children = [{}]
        for path in paths:
            u = 0
            for name in path:
                if name not in children[u]:
                    children[u][name] = len(children)
                    children.append({})
                u = children[u][name]
        labels = [0] * len(children)
        intern = {}
        freq = Counter()
        for u in range(len(children) - 1, 0, -1):
            if not children[u]:
                continue
            key = tuple(sorted((name, labels[v]) for name, v in children[u].items()))
            code = intern.setdefault(key, len(intern) + 1)
            labels[u] = code
            freq[code] += 1
        out = []
        stack = [(0, [])]
        while stack:
            u, path = stack.pop()
            for name, v in children[u].items():
                if freq[labels[v]] <= 1:
                    row = path + [name]
                    out.append(row)
                    stack.append((v, row))
        return out
