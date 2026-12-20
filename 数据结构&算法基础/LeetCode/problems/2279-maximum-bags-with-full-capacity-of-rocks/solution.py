class Solution:
    def maximumBags(self, capacity, rocks, additionalRocks):
        need = sorted(c - x for c, x in zip(capacity, rocks))
        for i, x in enumerate(need):
            if x > additionalRocks:
                return i
            additionalRocks -= x
        return len(need)
