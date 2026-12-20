class Solution:
    def getDescentPeriods(self, prices):
        length = ans = 0
        prev = 0
        for x in prices:
            length = length + 1 if prev - x == 1 else 1
            ans += length
            prev = x
        return ans
