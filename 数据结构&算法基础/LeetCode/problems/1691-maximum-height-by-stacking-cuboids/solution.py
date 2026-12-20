class Solution:
    def maxHeight(self, cuboids):
        a = sorted(sorted(box) for box in cuboids)
        dp = []
        for i, (x, y, z) in enumerate(a):
            above = 0
            for j in range(i):
                if a[j][1] <= y and a[j][2] <= z and dp[j] > above:
                    above = dp[j]
            dp.append(above + z)
        return max(dp)
