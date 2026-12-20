class Solution:
    def shortestToChar(self, s, c):
        n = len(s)
        pos = -n
        ans = []
        for i, x in enumerate(s):
            if x == c:
                pos = i
            ans.append(i - pos)
        pos = 2 * n
        for i in range(n - 1, -1, -1):
            if s[i] == c:
                pos = i
            if pos - i < ans[i]:
                ans[i] = pos - i
        return ans
