class Solution:
    def numSpecial(self, mat):
        cols = list(map(sum, zip(*mat)))
        return sum(cols[row.index(1)] == 1 for row in mat if sum(row) == 1)
