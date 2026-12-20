class Solution:
    def numDecodings(self, s: str) -> int:
        two, one = 1, int(s[0] != "0")
        for i in range(1, len(s)):
            current = one if s[i] != "0" else 0
            if s[i - 1] == "1" or (s[i - 1] == "2" and s[i] <= "6"):
                current += two
            two, one = one, current
        return one
