class Solution:
    def findKthNumber(self, n, k):
        prefix = 1
        k -= 1
        while k:
            lo, hi = prefix, prefix + 1
            count = 0
            while lo <= n:
                count += min(hi, n + 1) - lo
                lo *= 10
                hi *= 10
            if count <= k:
                prefix += 1
                k -= count
            else:
                prefix *= 10
                k -= 1
        return prefix
