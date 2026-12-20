class Solution:
    def largeGroupPositions(self, s):
        ans = []
        i = 0
        for j in range(1, len(s) + 1):
            if j == len(s) or s[j] != s[i]:
                if j - i >= 3:
                    ans.append([i, j - 1])
                i = j
        return ans
