class Solution:
    def articleMatch(self, s: str, p: str) -> bool:
        # 第 j 位为真表示当前文本前缀能被前 j 个模式单元完整匹配。
        units = []
        for symbol in p:
            if symbol == "*":
                units[-1] = (units[-1][0], True)
            else:
                units.append((symbol, False))
        dp = [True] + [False] * len(units)
        for j, (_, repeat) in enumerate(units, 1):
            dp[j] = repeat and dp[j - 1]
        for ch in s:
            diagonal, dp[0] = dp[0], False
            for j, (pattern, repeat) in enumerate(units, 1):
                old = dp[j]
                match = pattern == "." or pattern == ch
                dp[j] = (
                    (dp[j - 1] or (match and old)) if repeat else (match and diagonal)
                )
                diagonal = old
        return dp[-1]
