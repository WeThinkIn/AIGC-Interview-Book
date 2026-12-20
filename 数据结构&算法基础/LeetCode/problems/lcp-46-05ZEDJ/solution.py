class Solution:
    def volunteerDeployment(self, finalCnt, totalNum, edges, plans):
        n = len(finalCnt) + 1
        graph = [[] for _ in range(n)]
        for i, j in edges:
            graph[i].append(j)
            graph[j].append(i)
        a = [1] + [0] * (n - 1)
        b = [0] + finalCnt
        for op, i in reversed(plans):
            if op == 1:
                a[i] *= 2
                b[i] *= 2
            else:
                sign = -1 if op == 2 else 1
                u, v = sign * a[i], sign * b[i]
                for j in graph[i]:
                    a[j] += u
                    b[j] += v
        x = (totalNum - sum(b)) // sum(a)
        return [k * x + v for k, v in zip(a, b)]
