class Solution:
    def minSwapsCouples(self, row):
        pos = [0] * len(row)
        for i, x in enumerate(row):
            pos[x] = i
        swaps = 0
        for i in range(0, len(row), 2):
            other = row[i] ^ 1
            j = pos[other]
            if j != i + 1:
                displaced = row[i + 1]
                row[i + 1], row[j] = other, displaced
                pos[other], pos[displaced] = i + 1, j
                swaps += 1
        return swaps
