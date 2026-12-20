from collections import defaultdict


class Solution:
    def smallestTrimmedNumbers(self, nums, queries):
        ask = defaultdict(list)
        for i, (k, w) in enumerate(queries):
            ask[w].append((i, k - 1))
        ans = [0] * len(queries)
        order = list(range(len(nums)))
        for w in range(1, max(ask) + 1):
            buckets = [[] for _ in range(10)]
            for j in order:
                buckets[ord(nums[j][-w]) - 48].append(j)
            order = [j for bucket in buckets for j in bucket]
            for i, k in ask.get(w, ()):
                ans[i] = order[k]
        return ans
