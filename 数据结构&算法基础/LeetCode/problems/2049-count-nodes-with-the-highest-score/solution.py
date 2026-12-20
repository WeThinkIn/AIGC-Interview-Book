class Solution:
    def countHighestScoreNodes(self, parents):
        n = len(parents)
        children = [[] for _ in parents]
        for i in range(1, n):
            children[parents[i]].append(i)
        order = [0]
        for u in order:
            order.extend(children[u])
        size = [1] * n
        best = count = 0
        for u in reversed(order):
            score = 1
            for v in children[u]:
                size[u] += size[v]
                score *= size[v]
            if size[u] < n:
                score *= n - size[u]
            if score > best:
                best, count = score, 1
            elif score == best:
                count += 1
        return count
