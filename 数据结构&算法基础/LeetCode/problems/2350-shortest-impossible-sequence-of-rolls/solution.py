class Solution:
    def shortestSequence(self, rolls, k):
        seen = set()
        length = 1
        for x in rolls:
            seen.add(x)
            if len(seen) == k:
                seen.clear()
                length += 1
        return length
