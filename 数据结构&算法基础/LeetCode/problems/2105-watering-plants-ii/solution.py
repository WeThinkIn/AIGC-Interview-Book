class Solution:
    def minimumRefill(self, plants, capacityA, capacityB):
        i, j = 0, len(plants) - 1
        a, b = capacityA, capacityB
        ans = 0
        while i < j:
            if a < plants[i]:
                a = capacityA
                ans += 1
            if b < plants[j]:
                b = capacityB
                ans += 1
            a -= plants[i]
            b -= plants[j]
            i += 1
            j -= 1
        return ans + (i == j and max(a, b) < plants[i])
