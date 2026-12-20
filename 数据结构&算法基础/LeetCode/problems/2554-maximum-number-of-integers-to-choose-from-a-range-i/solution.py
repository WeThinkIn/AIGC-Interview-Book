class Solution:
    def maxCount(self, banned, n, maxSum):
        ban = set(banned)
        ans = 0
        for x in range(1, n + 1):
            if x > maxSum:
                break
            if x not in ban:
                ans += 1
                maxSum -= x
        return ans
