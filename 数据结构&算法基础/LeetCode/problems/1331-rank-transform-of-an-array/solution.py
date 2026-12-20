class Solution:
    def arrayRankTransform(self, arr):
        ranks = {x: i for i, x in enumerate(sorted(set(arr)), 1)}
        return [ranks[x] for x in arr]
