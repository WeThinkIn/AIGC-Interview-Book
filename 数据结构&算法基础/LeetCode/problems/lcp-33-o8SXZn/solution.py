class Solution:
    def storeWater(self, bucket, vat):
        highest = max(vat)
        if highest == 0:
            return 0
        best = highest + sum(x == 0 and need > 0 for x, need in zip(bucket, vat))
        for t in range(1, highest + 1):
            if t >= best:
                break
            cost = t
            for x, need in zip(bucket, vat):
                cost += max(0, (need + t - 1) // t - x)
                if cost >= best:
                    break
            if cost < best:
                best = cost
        return best
