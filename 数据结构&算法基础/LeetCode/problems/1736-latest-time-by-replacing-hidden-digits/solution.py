class Solution:
    def maximumTime(self, time):
        a, b, _, c, d = time
        if a == "?":
            a = "2" if b == "?" or b < "4" else "1"
        if b == "?":
            b = "3" if a == "2" else "9"
        return a + b + ":" + ("5" if c == "?" else c) + ("9" if d == "?" else d)
