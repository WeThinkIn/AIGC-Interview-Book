class Solution:
    def totalBeauty(self, nums):
        mod = 1_000_000_007
        limit = max(nums)
        phi = list(range(limit + 1))
        for p in range(2, limit + 1):
            if phi[p] == p:
                for j in range(p, limit + 1, p):
                    phi[j] -= phi[j] // p
        groups = {}
        for x in nums:
            groups.setdefault(x, [])
        for d in range(1, limit + 1):
            for x in range(d, limit + 1, d):
                if x in groups:
                    groups[x].append(d)
        trees = {}
        answer = 0
        for x in nums:
            for d in groups[x]:
                if d not in trees:
                    trees[d] = [0] * (limit // d + 1)
                tree = trees[d]
                j = x // d - 1
                count = 1
                while j:
                    count += tree[j]
                    j -= j & -j
                count %= mod
                answer = (answer + phi[d] * count) % mod
                j = x // d
                while j < len(tree):
                    tree[j] = (tree[j] + count) % mod
                    j += j & -j
        return answer
