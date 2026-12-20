class Solution:
    def kidsWithCandies(self, candies, extraCandies):
        peak = max(candies)
        return [x + extraCandies >= peak for x in candies]
