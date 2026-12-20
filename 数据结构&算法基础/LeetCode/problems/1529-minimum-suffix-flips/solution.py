class Solution:
    def minFlips(self, target):
        last = "0"
        ans = 0
        for x in target:
            if x != last:
                ans += 1
            last = x
        return ans
