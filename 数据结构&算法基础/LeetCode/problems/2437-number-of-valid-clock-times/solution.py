class Solution:
    def countTime(self, time):
        def options(pattern, n):
            return sum(
                (pattern[0] == "?" or pattern[0] == str(x // 10))
                and (pattern[1] == "?" or pattern[1] == str(x % 10))
                for x in range(n)
            )

        return options(time[:2], 24) * options(time[3:], 60)
