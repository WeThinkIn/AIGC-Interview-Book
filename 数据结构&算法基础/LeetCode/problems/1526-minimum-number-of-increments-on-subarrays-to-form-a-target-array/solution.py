class Solution:
    def minNumberOperations(self, target):
        total = prev = 0
        for x in target:
            if x > prev:
                total += x - prev
            prev = x
        return total
