class Solution:
    def construct2DArray(self, original, m, n):
        if m * n != len(original):
            return []
        return [original[i : i + n] for i in range(0, len(original), n)]
