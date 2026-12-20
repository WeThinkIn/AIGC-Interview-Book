class Solution:
    def closestToTarget(self, arr, target):
        values = set()
        best = abs(arr[0] - target)
        for x in arr:
            values = {x & v for v in values}
            values.add(x)
            for v in values:
                diff = abs(v - target)
                if diff < best:
                    best = diff
                    if not diff:
                        return 0
        return best
