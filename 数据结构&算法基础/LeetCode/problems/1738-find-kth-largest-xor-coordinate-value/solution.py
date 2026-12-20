class Solution:
    def kthLargestValue(self, matrix, k):
        high = [0] * 1024
        prev = [0] * len(matrix[0])
        for row in matrix:
            x = 0
            for j, a in enumerate(row):
                x ^= a
                prev[j] ^= x
                row[j] = prev[j]
                high[prev[j] >> 10] += 1
        for b in range(1023, -1, -1):
            if k <= high[b]:
                break
            k -= high[b]
        low = [0] * 1024
        for row in matrix:
            for x in row:
                if x >> 10 == b:
                    low[x & 1023] += 1
        for x in range(1023, -1, -1):
            k -= low[x]
            if k <= 0:
                return (b << 10) + x
