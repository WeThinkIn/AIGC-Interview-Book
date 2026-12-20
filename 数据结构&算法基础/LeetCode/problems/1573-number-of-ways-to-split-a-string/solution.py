class Solution:
    def numWays(self, s):
        n = len(s)
        mod = 1000000007
        count = s.count("1")
        if count % 3:
            return 0
        if not count:
            return (n - 1) * (n - 2) // 2 % mod
        unit = count // 3
        first = second = seen = 0
        for c in s:
            seen += c == "1"
            if seen == unit:
                first += 1
            if seen == 2 * unit:
                second += 1
        return first * second % mod
