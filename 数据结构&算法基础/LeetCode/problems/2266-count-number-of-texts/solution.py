class Solution:
    def countTexts(self, pressedKeys):
        mod = 1000000007
        prev = ""
        a, b, c, d = 0, 0, 0, 1
        for ch in pressedKeys:
            if ch != prev:
                a = b = c = 0
                prev = ch
            ways = b + c + d
            if ch in "79":
                ways += a
            a, b, c, d = b, c, d, ways % mod
        return d
