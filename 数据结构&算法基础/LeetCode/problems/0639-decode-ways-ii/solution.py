class Solution:
    def numDecodings(self, s):
        mod = 10**9 + 7
        older, ways = 0, 1
        prev = ""
        for c in s:
            a = 9 if c == "*" else int(c != "0")
            if prev == "*":
                b = 15 if c == "*" else 2 if c <= "6" else 1
            elif prev == "1":
                b = 9 if c == "*" else 1
            elif prev == "2":
                b = 6 if c == "*" else int(c <= "6")
            else:
                b = 0
            older, ways = ways, (ways * a + older * b) % mod
            prev = c
        return ways
