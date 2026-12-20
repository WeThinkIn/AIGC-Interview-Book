class Solution:
    def wateringPlants(self, plants, capacity):
        water = capacity
        steps = len(plants)
        for i, x in enumerate(plants):
            if water < x:
                steps += 2 * i
                water = capacity
            water -= x
        return steps
