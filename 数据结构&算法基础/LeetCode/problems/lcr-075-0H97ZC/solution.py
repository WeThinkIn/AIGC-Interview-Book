from collections import Counter


class Solution:
    def relativeSortArray(self, arr1, arr2):
        freq = Counter(arr1)
        result = []
        for x in arr2:
            result.extend([x] * freq.pop(x))
        for x in sorted(freq):
            result.extend([x] * freq[x])
        return result
