class Solution:
    def numDecodings(self, s: str) -> int:
        a, b = 1, 0
        nxt = "9"
        for ch in reversed(s):
            if ch == "0":
                a, b = 0, a
            elif ch == "1" or (ch == "2" and nxt < "7"):
                a, b = a + b, a
            else:
                b = a
            nxt = ch
        return a
