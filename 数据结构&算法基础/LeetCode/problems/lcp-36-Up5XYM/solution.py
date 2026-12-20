from collections import Counter


class Solution:
    def maxGroupNumber(self, tiles: list[int]) -> int:
        freq = Counter(tiles)
        dp = {(0, 0): 0}
        previous = -2
        for value in sorted(freq):
            if value != previous + 1:
                dp = {(0, 0): dp[0, 0]}
            available = freq[value]
            nxt = {}
            for (older, last), score in dp.items():
                free = available - older - last
                for starts in range(min(2, free) + 1):
                    key = (last, starts)
                    count = score + starts + (free - starts) // 3
                    if count > nxt.get(key, -1):
                        nxt[key] = count
            dp = nxt
            previous = value
        return dp[0, 0]
