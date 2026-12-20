class Solution:
    def shortestSuperstring(self, words):
        n = len(words)
        extra = [[""] * n for _ in words]
        for i, u in enumerate(words):
            for j, v in enumerate(words):
                k = min(len(u), len(v))
                while k and not u.endswith(v[:k]):
                    k -= 1
                extra[i][j] = v[k:]
        size = 1 << n
        dp = [[None] * n for _ in range(size)]
        for i, w in enumerate(words):
            dp[1 << i][i] = w
        for mask in range(1, size):
            rest = size - 1 - mask
            for i, text in enumerate(dp[mask]):
                if text is None:
                    continue
                left = rest
                while left:
                    bit = left & -left
                    j = bit.bit_length() - 1
                    new = dp[mask | bit]
                    part = extra[i][j]
                    if new[j] is None or len(text) + len(part) < len(new[j]):
                        new[j] = text + part
                    left -= bit
        return min(dp[-1], key=len)
