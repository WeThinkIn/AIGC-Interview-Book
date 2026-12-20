class Solution:
    def maximumEvenSplit(self, finalSum):
        if finalSum % 2:
            return []
        out = []
        value = 2
        while value <= finalSum:
            out.append(value)
            finalSum -= value
            value += 2
        out[-1] += finalSum
        return out
