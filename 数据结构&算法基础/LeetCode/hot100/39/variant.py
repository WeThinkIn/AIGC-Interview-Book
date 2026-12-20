class Solution:
    def combinationSum(self, candidates, target):
        ways = [[] for _ in range(target + 1)]
        ways[0] = [[]]
        for x in sorted(candidates):
            for total in range(x, target + 1):
                ways[total].extend(row + [x] for row in ways[total - x])
        return ways[-1]
