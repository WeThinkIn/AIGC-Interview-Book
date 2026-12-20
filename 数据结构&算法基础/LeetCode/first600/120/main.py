class Solution:
    def minimumTotal(self, triangle):
        for i in range(len(triangle) - 2, -1, -1):
            below = triangle[i + 1]
            for j in range(i + 1):
                triangle[i][j] += min(below[j], below[j + 1])
        return triangle[0][0]
