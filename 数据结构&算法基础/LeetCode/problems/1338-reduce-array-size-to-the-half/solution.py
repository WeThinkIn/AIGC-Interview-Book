from collections import Counter


class Solution:
    def minSetSize(self, arr):
        freq = Counter(arr)
        buckets = [0] * (len(arr) + 1)
        for times in freq.values():
            buckets[times] += 1
        need = len(arr) // 2
        ans = 0
        for f in range(len(arr), 0, -1):
            if not buckets[f]:
                continue
            take = min(buckets[f], (need + f - 1) // f)
            need -= take * f
            ans += take
            if need <= 0:
                return ans
        return ans
