class Solution:
    def numOfBurgers(self, tomatoSlices, cheeseSlices):
        extra = tomatoSlices - 2 * cheeseSlices
        if extra < 0 or extra % 2 or extra > 2 * cheeseSlices:
            return []
        a = extra // 2
        return [a, cheeseSlices - a]
