class Solution:
    def filterRestaurants(self, restaurants, veganFriendly, maxPrice, maxDistance):
        valid = [
            (score, i)
            for i, score, v, p, d in restaurants
            if v >= veganFriendly and p <= maxPrice and d <= maxDistance
        ]
        valid.sort(reverse=True)
        return [i for _, i in valid]
