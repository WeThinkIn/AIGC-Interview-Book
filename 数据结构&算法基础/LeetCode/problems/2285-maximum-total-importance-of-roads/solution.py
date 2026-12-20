class Solution:
    def maximumImportance(self, n, roads):
        degree = [0] * n
        for x, y in roads:
            degree[x] += 1
            degree[y] += 1
        degree.sort()
        return sum(i * d for i, d in enumerate(degree, 1))
