from collections import Counter


class Solution:
    def reorganizeString(self, s):
        counts = Counter(s)
        top = max(counts, key=counts.get)
        if counts[top] > (len(s) + 1) // 2:
            return ""
        out = [""] * len(s)
        i = 0
        for c, n in [(top, counts.pop(top)), *counts.items()]:
            for _ in range(n):
                if i >= len(s):
                    i = 1
                out[i] = c
                i += 2
        return "".join(out)
