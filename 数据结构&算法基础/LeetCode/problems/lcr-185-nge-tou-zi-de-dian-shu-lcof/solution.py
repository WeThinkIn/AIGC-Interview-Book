class Solution:
    def statisticsProbability(self, num):
        ways = [1]
        for _ in range(num):
            nxt = [0] * (len(ways) + 5)
            window = 0
            for j in range(len(nxt)):
                if j < len(ways):
                    window += ways[j]
                if j >= 6:
                    window -= ways[j - 6]
                nxt[j] = window
            ways = nxt
        total = 6**num
        return [v / total for v in ways]
