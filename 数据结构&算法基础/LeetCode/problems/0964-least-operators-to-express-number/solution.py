class Solution:
    def leastOpsExpressTarget(self, x, target):
        target, d = divmod(target, x)
        pos, neg = 2 * d, 2 * (x - d)
        i = 1
        while target:
            target, d = divmod(target, x)
            pos, neg = (
                min(pos + d * i, neg + (d + 1) * i),
                min(pos + (x - d) * i, neg + (x - d - 1) * i),
            )
            i += 1
        return min(pos, neg + i) - 1
