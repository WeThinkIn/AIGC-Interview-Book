class Solution:
    def distributeCandies(self, candyType):
        limit = len(candyType) // 2
        seen = set()
        for x in candyType:
            seen.add(x)
            if len(seen) == limit:
                return limit
        return len(seen)
