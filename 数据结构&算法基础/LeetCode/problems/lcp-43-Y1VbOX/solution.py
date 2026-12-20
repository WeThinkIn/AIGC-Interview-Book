from itertools import product


class Solution:
    def trafficCommand(self, directions):
        sizes = [len(lane) + 1 for lane in directions]
        a, b, c, d = sizes
        stride = (b * c * d, c * d, d, 1)
        lanes = [[-1] + ["ESWN".index(x) for x in line] for line in directions]
        steps = {}
        for tails in product(*(set(line) for line in lanes)):
            selections = [(0, ())]
            for origin, target in enumerate(tails):
                if target == -1:
                    continue
                lo, hi = sorted((2 * origin, 2 * target + 1))
                selections += [
                    (delta + stride[origin], paths + ((lo, hi),))
                    for delta, paths in selections
                    if all(
                        lo not in (x, y)
                        and hi not in (x, y)
                        and (lo < x < hi) == (lo < y < hi)
                        for x, y in paths
                    )
                ]
            steps[tails] = [offset for offset, _ in selections[1:]]
        # 四个前缀长度对应一维数组中的一个下标。
        dp = bytearray(a * b * c * d)
        for i, tails in enumerate(product(*lanes)):
            if i:
                best = 255
                for delta in steps[tails]:
                    value = dp[i - delta]
                    if value < best:
                        best = value
                dp[i] = best + 1
        return dp[-1]
