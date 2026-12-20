from collections import Counter
from random import randrange


class Solution:
    def topKFrequent(self, nums, k):
        freq = Counter(nums)
        keys = list(freq)
        left, right = 0, len(keys)
        if k == right:
            return keys
        while left < right:
            pivot = freq[keys[randrange(left, right)]]
            a = i = left
            b = right
            while i < b:
                f = freq[keys[i]]
                if f > pivot:
                    keys[a], keys[i] = keys[i], keys[a]
                    i += 1
                    a += 1
                elif f < pivot:
                    b -= 1
                    keys[b], keys[i] = keys[i], keys[b]
                else:
                    i += 1
            if k < a:
                right = a
            elif k > b:
                left = b
            else:
                break
        return keys[:k]
