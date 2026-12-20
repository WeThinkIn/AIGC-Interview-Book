class Solution:
    def canCross(self, stones):
        if stones[1] != 1:
            return False
        if any(stones[i] - stones[i - 1] > i for i in range(2, len(stones))):
            return False
        target = stones[-1]
        steps = {x: set() for x in stones}
        steps[0].add(0)
        for x in stones:
            for k in steps[x]:
                for d in (k + 1, k, k - 1):
                    if d <= 0:
                        continue
                    y = x + d
                    if y == target:
                        return True
                    if y in steps:
                        steps[y].add(d)
        return False
