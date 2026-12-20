from collections import Counter


class Solution:
    def findLeastNumOfUniqueInts(self, arr, k):
        freq = Counter(arr)
        buckets = [0] * (k + 1)
        for count in freq.values():
            if count <= k:
                buckets[count] += 1
        remain = len(freq)
        for f in range(1, k + 1):
            if k < f:
                break
            remove = min(buckets[f], k // f)
            remain -= remove
            k -= remove * f
        return remain
