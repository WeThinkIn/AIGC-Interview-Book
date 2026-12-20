from functools import lru_cache


class Solution:
    def countRoutes(self, locations, start, finish, fuel):
        mod = 1000000007
        n = len(locations)
        g = [
            [
                (j, abs(x - y))
                for j, y in enumerate(locations)
                if i != j and abs(x - y) <= fuel
            ]
            for i, x in enumerate(locations)
        ]

        @lru_cache(None)
        def ways(i, left):
            if abs(locations[i] - locations[finish]) > left:
                return 0
            count = int(i == finish)
            for j, d in g[i]:
                if d <= left:
                    count += ways(j, left - d)
            return count % mod

        return ways(start, fuel)
