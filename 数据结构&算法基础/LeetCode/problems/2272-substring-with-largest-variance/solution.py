from collections import defaultdict


class Solution:
    def largestVariance(self, s):
        pos = defaultdict(list)
        for i, x in enumerate(s):
            pos[x].append(i)
        best = 0
        for a, A in pos.items():
            for b, B in pos.items():
                if a == b or len(A) - 1 <= best:
                    continue
                i = j = free = 0
                with_b = -len(s)
                while i < len(A) or j < len(B):
                    if j == len(B) or i < len(A) and A[i] < B[j]:
                        i += 1
                        free += 1
                        with_b += 1
                    else:
                        j += 1
                        with_b = max(with_b, free) - 1
                        free = 0
                    if with_b > best:
                        best = with_b
        return best
