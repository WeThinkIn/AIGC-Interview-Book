class Solution:
    def numSubmat(self, mat):
        h = [0] * len(mat[0])
        ans = 0
        for row in mat:
            stack = []
            total = 0
            for j, x in enumerate(row):
                h[j] = h[j] + 1 if x else 0
                height = h[j]
                width = 1
                while stack and stack[-1][0] >= height:
                    old, count = stack.pop()
                    width += count
                    total -= old * count
                total += width * height
                stack.append((height, width))
                ans += total
        return ans
