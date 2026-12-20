class Solution:
    def checkPartitioning(self, s):
        masks = {}
        for i, c in enumerate(s):
            masks[c] = masks.get(c, 0) | (1 << i)
        last = 1 << (len(s) - 1)
        ends = suffix = middle = 0
        for i in range(len(s) - 1, -1, -1):
            ends = ((ends << 1) | (3 << i)) & masks[s[i]]
            if i == 0:
                return bool(ends & (middle >> 1))
            if ends & (suffix >> 1):
                middle |= 1 << i
            if ends & last:
                suffix |= 1 << i
