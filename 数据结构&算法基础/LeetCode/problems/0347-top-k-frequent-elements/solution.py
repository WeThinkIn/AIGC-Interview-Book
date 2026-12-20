from collections import Counter


class Solution:
    def topKFrequent(self, nums, k):
        freq = Counter(nums)
        buckets = [None] * (max(freq.values()) + 1)
        for x, count in freq.items():
            if buckets[count] is None:
                buckets[count] = []
            buckets[count].append(x)
        result = []
        for group in reversed(buckets):
            if group:
                result.extend(group)
                if len(result) >= k:
                    return result[:k]
