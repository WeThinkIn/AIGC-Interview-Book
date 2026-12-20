class Solution:
    def createSortedArray(self, instructions):
        mod = 1000000007
        m = max(instructions)
        tree = [0] * (m + 1)

        def prefix(i):
            s = 0
            while i:
                s += tree[i]
                i -= i & -i
            return s

        ans = 0
        for size, x in enumerate(instructions):
            ans += min(prefix(x - 1), size - prefix(x))
            while x <= m:
                tree[x] += 1
                x += x & -x
        return ans % mod
