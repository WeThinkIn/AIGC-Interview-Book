class Solution:
    def canCompleteCircuit(self, gas, cost):
        total = current = start = 0
        for i, (g, c) in enumerate(zip(gas, cost)):
            delta = g - c
            total += delta
            current += delta
            if current < 0:
                start = i + 1
                current = 0
        return start if total >= 0 else -1
