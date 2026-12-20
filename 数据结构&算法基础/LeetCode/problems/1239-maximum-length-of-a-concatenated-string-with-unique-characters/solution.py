class Solution:
    def maxLength(self, arr):
        masks = [0]
        for w in arr:
            if len(set(w)) != len(w):
                continue
            v = sum(1 << (ord(c) - 97) for c in w)
            masks.extend([m | v for m in masks if not m & v])
        return max(m.bit_count() for m in masks)
