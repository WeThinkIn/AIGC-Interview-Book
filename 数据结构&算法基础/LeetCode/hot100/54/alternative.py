class Solution:
    def spiralOrder(self, matrix):
        out = []
        top, left = 0, 0
        bottom, right = len(matrix), len(matrix[0])
        while top < bottom and left < right:
            out.extend(matrix[top][left:right])
            top += 1
            if top == bottom:
                break
            right -= 1
            for i in range(top, bottom):
                out.append(matrix[i][right])
            if left == right:
                break
            bottom -= 1
            out.extend(matrix[bottom][left:right][::-1])
            for i in range(bottom - 1, top - 1, -1):
                out.append(matrix[i][left])
            left += 1
        return out
