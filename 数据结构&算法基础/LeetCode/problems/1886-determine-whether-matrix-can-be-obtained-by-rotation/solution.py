class Solution:
    def findRotation(self, mat, target):
        a = mat
        for _ in range(4):
            if a == target:
                return True
            a = [list(row) for row in zip(*a[::-1])]
        return False
