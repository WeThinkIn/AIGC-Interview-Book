class Solution:
    def maxSatisfied(self, customers, grumpy, minutes):
        base = gain = best = 0
        for i, x in enumerate(customers):
            if not grumpy[i]:
                base += x
            else:
                gain += x
            if i >= minutes and grumpy[i - minutes]:
                gain -= customers[i - minutes]
            if gain > best:
                best = gain
        return base + best
