class Solution:
    def longestIncreasingPath(self, matrix):
        m, n = len(matrix), len(matrix[0])
        w = n + 2
        a = [-1] * w
        for row in matrix:
            a.append(-1)
            a.extend(row)
            a.append(-1)
        a.extend([-1] * w)
        out = bytearray(len(a))
        queue = []
        for base in range(w, (m + 1) * w, w):
            for i in range(base + 1, base + n + 1):
                x = a[i]
                d = (a[i - 1] > x) + (a[i + 1] > x) + (a[i - w] > x) + (a[i + w] > x)
                if d:
                    out[i] = d
                else:
                    queue.append(i)
        answer = 0
        while queue:
            nxt = []
            answer += 1
            for i in queue:
                x = a[i]
                for j in (i - 1, i + 1, i - w, i + w):
                    if a[j] < x and out[j]:
                        out[j] -= 1
                        if out[j] == 0:
                            nxt.append(j)
            queue = nxt
        return answer
