class Solution:
    def countPalindromicSubsequence(self, s):
        ans = 0
        for c in set(s):
            i, j = s.find(c), s.rfind(c)
            if j > i + 1:
                ans += len(set(s[i + 1 : j]))
        return ans
