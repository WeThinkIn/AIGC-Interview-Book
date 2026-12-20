from collections import defaultdict


class Solution:
    def accountsMerge(self, accounts):
        parent = list(range(len(accounts)))
        size = [1] * len(parent)

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        owners = {}
        for i, items in enumerate(accounts):
            for email in items[1:]:
                if email not in owners:
                    owners[email] = i
                    continue
                x, y = find(i), find(owners[email])
                if x != y:
                    if size[x] < size[y]:
                        x, y = y, x
                    parent[y] = x
                    size[x] += size[y]
        merged = defaultdict(list)
        for email, i in owners.items():
            merged[find(i)].append(email)
        return [[accounts[i][0], *sorted(group)] for i, group in merged.items()]
