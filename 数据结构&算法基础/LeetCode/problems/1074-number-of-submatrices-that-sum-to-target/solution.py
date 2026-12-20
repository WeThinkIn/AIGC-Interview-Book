class Solution:
    def numSubmatrixSumTarget(self, matrix, target):
        if len(matrix) > len(matrix[0]):
            matrix = list(zip(*matrix))
        m, n = len(matrix), len(matrix[0])
        answer = 0
        for i in range(m):
            sums = [0] * n
            for j in range(i, m):
                hist = {0: 1}
                prefix = 0
                for k, x in enumerate(matrix[j]):
                    sums[k] += x
                    prefix += sums[k]
                    answer += hist.get(prefix - target, 0)
                    hist[prefix] = hist.get(prefix, 0) + 1
        return answer
