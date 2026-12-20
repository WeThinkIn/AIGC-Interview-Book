class Solution:
    def waysToBuildRooms(self, prevRoom):
        n = len(prevRoom)
        children = [[] for _ in range(n)]
        for i in range(1, n):
            children[prevRoom[i]].append(i)
        order = [0]
        for i in order:
            order.extend(children[i])
        size = [1] * n
        mod = 1000000007
        denom = factorial = 1
        for i in reversed(order):
            factorial = factorial * (i + 1) % mod
            denom = denom * size[i] % mod
            if i:
                size[prevRoom[i]] += size[i]
        return factorial * pow(denom, mod - 2, mod) % mod
