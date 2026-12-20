class Solution:
    def componentValue(self, nums, edges):
        n = len(nums)
        graph = [[] for _ in nums]
        for a, b in edges:
            graph[a].append(b)
            graph[b].append(a)
        order = [0]
        parent = [-1] * n
        for u in order:
            for v in graph[u]:
                if v != parent[u]:
                    parent[v] = u
                    order.append(v)
        total = sum(nums)
        for pieces in range(total // max(nums), 1, -1):
            if total % pieces:
                continue
            goal = total // pieces
            weights = nums.copy()
            for u in reversed(order):
                if weights[u] > goal:
                    break
                if weights[u] < goal and u:
                    weights[parent[u]] += weights[u]
            else:
                if weights[0] == goal:
                    return pieces - 1
        return 0
