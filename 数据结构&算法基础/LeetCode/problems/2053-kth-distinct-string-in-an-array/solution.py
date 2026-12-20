from collections import Counter


class Solution:
    def kthDistinct(self, arr, k):
        freq = Counter(arr)
        for s in arr:
            if freq[s] == 1:
                k -= 1
                if not k:
                    return s
        return ""
