class Solution:
    def maxAbsValExpr(self, arr1, arr2):
        ans = 0
        for p, q in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            lo = hi = p * arr1[0] + q * arr2[0]
            for i, (x, y) in enumerate(zip(arr1, arr2)):
                v = p * x + q * y + i
                if v < lo:
                    lo = v
                if v > hi:
                    hi = v
            ans = max(ans, hi - lo)
        return ans
