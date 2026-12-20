class Solution:
    def uniquePathsWithObstacles(self, obstacleGrid: list[list[int]]) -> int:
        if obstacleGrid[0][0] or obstacleGrid[-1][-1]:
            return 0
        n = len(obstacleGrid[0])
        ways = [0] * (n + 1)
        ways[1] = 1
        for row in obstacleGrid:
            for j, wall in enumerate(row, 1):
                if wall:
                    ways[j] = 0
                else:
                    ways[j] += ways[j - 1]
        return ways[n]
