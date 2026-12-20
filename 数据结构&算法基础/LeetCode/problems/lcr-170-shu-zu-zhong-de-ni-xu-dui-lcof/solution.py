from bisect import bisect_left


class Solution:
    def reversePairs(self, record):
        ordered = sorted(set(record))
        m = len(ordered)
        tree = [0] * (m + 1)
        answer = 0
        for x in reversed(record):
            pos = bisect_left(ordered, x) + 1
            j = pos - 1
            while j:
                answer += tree[j]
                j -= j & -j
            j = pos
            while j <= m:
                tree[j] += 1
                j += j & -j
        return answer
