class Solution:
    def minimumCost(self, cost, roads):
        n = len(cost)
        if n == 1:
            return cost[0]
        graph = [[] for _ in cost]
        for x, y in roads:
            graph[x].append(y)
            graph[y].append(x)
        parent = [-1] * n
        seen = [-1] * n
        low = [0] * n
        seen[0] = 0
        timer = 0
        stack = [(0, iter(graph[0]))]
        pending = [0]
        blocks = []
        membership = [0] * n
        while stack:
            x, it = stack[-1]
            y = next(it, None)
            if y is not None:
                if seen[y] < 0:
                    timer += 1
                    parent[y] = x
                    low[y] = seen[y] = timer
                    pending.append(y)
                    stack.append((y, iter(graph[y])))
                elif y != parent[x] and seen[y] < low[x]:
                    low[x] = seen[y]
                continue
            stack.pop()
            p = parent[x]
            if p < 0:
                continue
            if low[x] < low[p]:
                low[p] = low[x]
            if low[x] >= seen[p]:
                block = [p]
                membership[p] += 1
                while True:
                    v = pending.pop()
                    block.append(v)
                    membership[v] += 1
                    if v == x:
                        break
                blocks.append(block)
        if len(blocks) == 1:
            return min(cost)
        prices = []
        for block in blocks:
            ordinary = [cost[v] for v in block if membership[v] == 1]
            if len(ordinary) == len(block) - 1:
                prices.append(min(ordinary))
        return sum(prices) - max(prices)
