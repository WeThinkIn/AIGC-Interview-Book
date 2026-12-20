class Solution:
    def createTargetArray(self, nums, index):
        n = len(nums)
        tree = [i & -i for i in range(n + 1)]
        out = [0] * n
        for x, k in zip(reversed(nums), reversed(index)):
            pos = 0
            step = 1 << (n.bit_length() - 1)
            while step:
                nxt = pos + step
                if nxt <= n and tree[nxt] <= k:
                    k -= tree[nxt]
                    pos = nxt
                step >>= 1
            out[pos] = x
            j = pos + 1
            while j <= n:
                tree[j] -= 1
                j += j & -j
        return out
