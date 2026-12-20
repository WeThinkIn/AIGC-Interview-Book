from collections import defaultdict


class Solution:
    def minCost(self, source, target, rules, costs):
        if len(source) != len(target):
            return -1
        options = defaultdict(list)
        for (pattern, replacement), cost in zip(rules, costs):
            checks = [(i, c) for i, c in enumerate(pattern) if c != "*"]
            options[replacement].append((cost + pattern.count("*"), checks))
        widths = sorted({len(rep) for rep in options})
        n = len(source)
        inf = 10**20
        dp = [inf] * (n + 1)
        dp[0] = 0
        for i in range(n):
            if dp[i] == inf:
                continue
            if source[i] == target[i] and dp[i] < dp[i + 1]:
                dp[i + 1] = dp[i]
            for width in widths:
                j = i + width
                if j > n:
                    break
                for cost, checks in options.get(target[i:j], ()):
                    if dp[i] + cost < dp[j] and all(
                        source[i + p] == c for p, c in checks
                    ):
                        dp[j] = dp[i] + cost
        return dp[n] if dp[n] != inf else -1
