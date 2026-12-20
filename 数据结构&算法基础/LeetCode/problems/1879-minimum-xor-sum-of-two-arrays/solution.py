class Solution:
    def minimumXORSum(self, nums1, nums2):
        n = len(nums1)
        cost = [[x ^ y for y in nums2] for x in nums1]
        dp = [0] * (1 << n)
        for mask in range(1, 1 << n):
            row = cost[mask.bit_count() - 1]
            bits = mask
            best = 1 << 60
            while bits:
                b = bits & -bits
                val = dp[mask ^ b] + row[b.bit_length() - 1]
                if val < best:
                    best = val
                bits -= b
            dp[mask] = best
        return dp[-1]
