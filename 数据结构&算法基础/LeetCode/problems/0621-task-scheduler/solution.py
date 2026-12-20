from collections import Counter


class Solution:
    def leastInterval(self, tasks, n):
        freq = Counter(tasks)
        high = max(freq.values())
        tied = sum(v == high for v in freq.values())
        return max(len(tasks), (high - 1) * (n + 1) + tied)
