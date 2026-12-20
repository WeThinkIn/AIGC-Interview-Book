class Solution:
    def minSwaps(self, grid):
        n = len(grid)
        limits = [next((j for j in range(n - 1, -1, -1) if row[j]), -1) for row in grid]
        ans = 0
        for i in range(n):
            j = i
            while j < n and limits[j] > i:
                j += 1
            if j == n:
                return -1
            ans += j - i
            limits.insert(i, limits.pop(j))
        return ans
