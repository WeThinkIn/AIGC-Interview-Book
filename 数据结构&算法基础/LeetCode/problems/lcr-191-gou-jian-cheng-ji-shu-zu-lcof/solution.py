class Solution:
    def statisticalResult(self, arrayA):
        n = len(arrayA)
        result = [1] * n
        left = 1
        for i, x in enumerate(arrayA):
            result[i] = left
            left *= x
        right = 1
        for i in range(n - 1, -1, -1):
            result[i] *= right
            right *= arrayA[i]
        return result
