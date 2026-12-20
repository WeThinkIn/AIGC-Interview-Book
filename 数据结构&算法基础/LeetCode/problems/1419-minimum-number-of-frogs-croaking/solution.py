class Solution:
    def minNumberOfFrogs(self, croakOfFrogs):
        stage = {x: i for i, x in enumerate("croak")}
        counts = [0] * 4
        active = best = 0
        for c in croakOfFrogs:
            j = stage[c]
            if j:
                if not counts[j - 1]:
                    return -1
                counts[j - 1] -= 1
            else:
                active += 1
                best = max(best, active)
            if j < 4:
                counts[j] += 1
            else:
                active -= 1
        return -1 if active else best
