class Solution:
    def bonus(self, n, leadership, operations):
        children = [[] for _ in range(n + 1)]
        for u, v in leadership:
            children[u].append(v)
        tin = [0] * (n + 1)
        tout = [0] * (n + 1)
        stack = [1]
        timer = 0
        while stack:
            v = stack.pop()
            if v < 0:
                tout[-v] = timer
            else:
                timer += 1
                tin[v] = timer
                stack.append(-v)
                stack.extend(children[v])
        base = [0] * (n + 1)
        weighted = [0] * (n + 1)

        def add(i, v):
            factor = (i - 1) * v
            while i <= n:
                base[i] += v
                weighted[i] += factor
                i += i & -i

        def prefix(i):
            pos = i
            total = 0
            while i:
                total += pos * base[i] - weighted[i]
                i -= i & -i
            return total

        ans = []
        for op in operations:
            kind, u = op[:2]
            l, r = tin[u], tout[u]
            if kind == 3:
                ans.append((prefix(r) - prefix(l - 1)) % 1000000007)
            else:
                if kind == 1:
                    r = l
                add(l, op[2])
                add(r + 1, -op[2])
        return ans
