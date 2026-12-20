from collections import defaultdict


class Solution:
    def matchReplacement(self, s, sub, mappings):
        base = defaultdict(int)
        for i, ch in enumerate(sub):
            base[ch] |= 1 << i
        masks = base.copy()
        for a, b in mappings:
            masks[b] |= base[a]
        last = 1 << (len(sub) - 1)
        state = 0
        for c in s:
            state = ((state << 1) | 1) & masks[c]
            if state & last:
                return True
        return False
