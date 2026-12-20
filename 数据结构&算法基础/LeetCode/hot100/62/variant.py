class Solution:
    def uniquePaths(self, m, n):
        width = min(m, n)
        row = [1] * width
        for _ in range(1, max(m, n)):
            for j in range(1, width):
                row[j] += row[j - 1]
        return row[-1]
