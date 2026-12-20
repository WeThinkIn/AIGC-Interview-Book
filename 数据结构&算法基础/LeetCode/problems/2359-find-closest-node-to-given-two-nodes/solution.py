class Solution:
    def closestMeetingNode(self, edges, node1, node2):
        n = len(edges)

        def distances(x):
            d = [n] * n
            step = 0
            while x != -1 and d[x] == n:
                d[x] = step
                step += 1
                x = edges[x]
            return d

        a = distances(node1)
        b = distances(node2)
        best = n
        ans = -1
        for i in range(n):
            cost = max(a[i], b[i])
            if cost < best:
                best = cost
                ans = i
        return ans
