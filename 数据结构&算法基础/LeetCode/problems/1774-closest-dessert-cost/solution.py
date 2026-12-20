class Solution:
    def closestCost(self, baseCosts, toppingCosts, target):
        bits = 0
        for b in baseCosts:
            bits |= 1 << b
        for t in toppingCosts:
            bits |= (bits << t) | (bits << (2 * t))
        if (bits >> target) & 1:
            return target
        lower = (bits & ((1 << target) - 1)).bit_length() - 1
        above = bits >> target
        if not above:
            return lower
        upper = target + (above & -above).bit_length() - 1
        return lower if lower >= 0 and target - lower <= upper - target else upper
