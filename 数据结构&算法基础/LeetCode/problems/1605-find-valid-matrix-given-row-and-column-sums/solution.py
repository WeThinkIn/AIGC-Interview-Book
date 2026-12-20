class Solution:
    def restoreMatrix(self, rowSum, colSum):
        rows = rowSum[:]
        cols = colSum[:]
        m, n = len(rows), len(cols)
        answer = [[0] * n for _ in range(m)]
        i = j = 0
        while i < m and j < n:
            value = min(rows[i], cols[j])
            answer[i][j] = value
            rows[i] -= value
            cols[j] -= value
            if rows[i] == 0:
                i += 1
            if cols[j] == 0:
                j += 1
        return answer
