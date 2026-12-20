class Solution:
    def countPoints(self, rings):
        colors = {"R": 1, "G": 2, "B": 4}
        rods = [0] * 10
        for i in range(0, len(rings), 2):
            rods[int(rings[i + 1])] |= colors[rings[i]]
        return rods.count(7)
