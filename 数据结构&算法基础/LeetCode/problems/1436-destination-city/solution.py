class Solution:
    def destCity(self, paths):
        starts = {a for a, b in paths}
        return next(b for a, b in paths if b not in starts)
