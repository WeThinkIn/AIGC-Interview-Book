class Solution:
    def canBeValid(self, s, locked):
        if len(s) % 2:
            return False
        low = high = 0
        for x, b in zip(s, locked):
            if b == "0":
                low -= 1
                high += 1
            elif x == "(":
                low += 1
                high += 1
            else:
                low -= 1
                high -= 1
            if high < 0:
                return False
            if low < 0:
                low = 1
        return low == 0
