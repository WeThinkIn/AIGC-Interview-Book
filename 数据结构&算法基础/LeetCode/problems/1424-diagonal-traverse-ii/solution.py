class Solution:
    def findDiagonalOrder(self, nums):
        diagonals = []
        for i, row in enumerate(nums):
            for j, x in enumerate(row):
                if i + j == len(diagonals):
                    diagonals.append([])
                diagonals[i + j].append(x)
        return [x for group in diagonals for x in reversed(group)]
