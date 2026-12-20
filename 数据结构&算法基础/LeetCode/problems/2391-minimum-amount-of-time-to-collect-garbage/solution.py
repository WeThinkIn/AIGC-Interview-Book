class Solution:
    def garbageCollection(self, garbage, travel):
        total = sum(map(len, garbage))
        seen = set()
        for i in range(len(garbage) - 1, 0, -1):
            seen.update(garbage[i])
            total += travel[i - 1] * len(seen)
        return total
