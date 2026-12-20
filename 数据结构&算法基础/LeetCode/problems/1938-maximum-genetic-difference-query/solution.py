class Solution:
    def maxGeneticDifference(self, parents, queries):
        n = len(parents)
        children = [[] for _ in range(n)]
        by_node = [[] for _ in range(n)]
        for i, p in enumerate(parents):
            if p < 0:
                root = i
            else:
                children[p].append(i)
        for j, (i, x) in enumerate(queries):
            by_node[i].append((j, x))
        base = 1 << (n - 1).bit_length()
        cnt = [0] * (base * 2)
        ans = [0] * len(queries)
        stack = [root]
        while stack:
            i = stack.pop()
            sign = 1
            if i < 0:
                i = ~i
                sign = -1
            p = base + i
            while p:
                cnt[p] += sign
                p //= 2
            if sign < 0:
                continue
            for j, x in by_node[i]:
                p, bit = 1, base >> 1
                while bit:
                    child = 2 * p + (not x & bit)
                    p = child if cnt[child] else child ^ 1
                    bit >>= 1
                ans[j] = x ^ (p - base)
            stack.append(~i)
            stack.extend(children[i])
        return ans
