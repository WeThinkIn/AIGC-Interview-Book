class Solution:
    def beautifulPartitions(self, s, k, minLength):
        n = len(s)
        prime = "2357"
        width = max(minLength, 2)
        if n < k * width or s[0] not in prime or s[-1] in prime:
            return 0
        cuts = (
            [0]
            + [i for i in range(1, n) if s[i - 1] not in prime and s[i] in prime]
            + [n]
        )
        if len(cuts) <= k:
            return 0
        dp = [1] + [0] * (len(cuts) - 1)
        for part in range(1, k + 1):
            nxt = [0] * len(cuts)
            j = total = 0
            for i, end in enumerate(cuts):
                while cuts[j] <= end - width:
                    total += dp[j]
                    j += 1
                nxt[i] = total % 1000000007
            dp = nxt
        return dp[-1]
