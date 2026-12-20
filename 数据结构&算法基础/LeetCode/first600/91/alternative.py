class Solution:
    def numDecodings(self, s):
        previous = ""
        older, ways = 0, 1
        for c in s:
            single = ways if c != "0" else 0
            if previous == "1" or (previous == "2" and c <= "6"):
                single += older
            if not single:
                return 0
            older, ways, previous = ways, single, c
        return ways
