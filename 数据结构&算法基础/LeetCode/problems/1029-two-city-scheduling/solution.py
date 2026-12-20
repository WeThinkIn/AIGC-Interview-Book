class Solution:
    def twoCitySchedCost(self, costs):
        delta = []
        total = 0
        for a, b in costs:
            total += b
            delta.append(a - b)
        delta.sort()
        return total + sum(delta[: len(costs) // 2])
