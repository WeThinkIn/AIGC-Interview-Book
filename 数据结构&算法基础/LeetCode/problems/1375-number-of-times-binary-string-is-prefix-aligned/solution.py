class Solution:
    def numTimesAllBlue(self, flips):
        right = ans = 0
        for count, x in enumerate(flips, 1):
            right = max(right, x)
            ans += count == right
        return ans
