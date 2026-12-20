class Solution:
    def largestSubmatrix(self, matrix):
        heights = [0] * len(matrix[0])
        order = []
        ans = 0
        for row in matrix:
            nxt = []
            for j in order:
                if row[j]:
                    heights[j] += 1
                    nxt.append(j)
                    ans = max(ans, len(nxt) * heights[j])
            for j, x in enumerate(row):
                if not x:
                    heights[j] = 0
                elif not heights[j]:
                    heights[j] = 1
                    nxt.append(j)
            ans = max(ans, len(nxt))
            order = nxt
        return ans
