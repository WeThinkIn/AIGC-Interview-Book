class Solution:
    def findFarmland(self, land):
        m, n = len(land), len(land[0])
        ans = []
        for i in range(m):
            for j in range(n):
                if not land[i][j] or i and land[i - 1][j] or j and land[i][j - 1]:
                    continue
                r, c = i, j
                while r + 1 < m and land[r + 1][j]:
                    r += 1
                while c + 1 < n and land[i][c + 1]:
                    c += 1
                ans.append([i, j, r, c])
        return ans
