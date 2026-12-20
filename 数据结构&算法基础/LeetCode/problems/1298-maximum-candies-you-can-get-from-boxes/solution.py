class Solution:
    def maxCandies(self, status, candies, keys, containedBoxes, initialBoxes):
        n = len(status)
        have = bytearray(n)
        opened = bytearray(n)
        ready = []

        def schedule(b):
            if have[b] and status[b] and not opened[b]:
                opened[b] = 1
                ready.append(b)

        for b in initialBoxes:
            have[b] = 1
            schedule(b)
        ans = 0
        for b in ready:
            ans += candies[b]
            for k in keys[b]:
                status[k] = 1
                schedule(k)
            for c in containedBoxes[b]:
                have[c] = 1
                schedule(c)
        return ans
