class Solution:
    def minimumCardPickup(self, cards):
        last = {}
        best = len(cards) + 1
        for i, x in enumerate(cards):
            if x in last:
                best = min(best, i - last[x] + 1)
                if best == 2:
                    return 2
            last[x] = i
        return best if best <= len(cards) else -1
