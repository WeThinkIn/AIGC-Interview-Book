class Solution:
    def friendRequests(self, n, restrictions, requests):
        parent = list(range(n))
        members = [{i} for i in range(n)]
        banned = [set() for _ in range(n)]
        for x, y in restrictions:
            banned[x].add(y)
            banned[y].add(x)

        def find(x):
            while x != parent[x]:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        ans = []
        for a, b in requests:
            x, y = find(a), find(b)
            if x == y:
                ans.append(True)
                continue
            if len(members[x]) < len(members[y]):
                x, y = y, x
            if not banned[x].isdisjoint(members[y]):
                ans.append(False)
                continue
            ans.append(True)
            parent[y] = x
            members[x].update(members[y])
            banned[x].update(banned[y])
            members[y].clear()
            banned[y].clear()
        return ans
