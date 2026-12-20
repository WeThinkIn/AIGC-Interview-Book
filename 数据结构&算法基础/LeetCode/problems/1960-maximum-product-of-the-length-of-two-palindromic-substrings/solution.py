class Solution:
    def maxProduct(self, s):
        n = len(s)
        radius = [0] * n
        prefix = [1] * n
        suffix = [1] * n
        l, r = 0, -1
        for i in range(n):
            d = 1 if i > r else min(radius[l + r - i], r - i + 1)
            while i >= d and i + d < n and s[i - d] == s[i + d]:
                d += 1
            radius[i] = d
            a, b = i - d + 1, i + d - 1
            if b > r:
                l, r = a, b
            prefix[b] = max(prefix[b], 2 * d - 1)
            suffix[a] = max(suffix[a], 2 * d - 1)
        for i in range(n - 2, -1, -1):
            prefix[i] = max(prefix[i], prefix[i + 1] - 2)
        for i in range(1, n):
            suffix[i] = max(suffix[i], suffix[i - 1] - 2)
            prefix[i] = max(prefix[i], prefix[i - 1])
        for i in range(n - 2, -1, -1):
            suffix[i] = max(suffix[i], suffix[i + 1])
        return max(prefix[i] * suffix[i + 1] for i in range(n - 1))
