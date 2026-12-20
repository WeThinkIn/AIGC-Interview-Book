class Solution:
    def generate(self, numRows):
        rows = []
        for i in range(numRows):
            row = [1] * (i + 1)
            value = 1
            for j in range(1, i // 2 + 1):
                value = value * (i - j + 1) // j
                row[j] = row[i - j] = value
            rows.append(row)
        return rows
