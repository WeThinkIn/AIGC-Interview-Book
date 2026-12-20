class Solution:
    def splitLoopedString(self, strs):
        chosen = [max(w, w[::-1]) for w in strs]
        joined = "".join(chosen)
        peak = max(joined)
        offset = 0
        best = ""
        for w in chosen:
            if peak in w:
                middle = joined[offset + len(w) :] + joined[:offset]
                for part in (w, w[::-1]):
                    for k, c in enumerate(part):
                        if c == peak:
                            best = max(best, part[k:] + middle + part[:k])
            offset += len(w)
        return best
