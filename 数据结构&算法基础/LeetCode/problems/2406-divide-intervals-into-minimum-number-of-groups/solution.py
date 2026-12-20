class Solution:
    def minGroups(self, intervals):
        starts = sorted(l for l, r in intervals)
        ends = sorted(r for l, r in intervals)
        groups = 0
        for i, x in enumerate(starts):
            if x <= ends[i - groups]:
                groups += 1
        return groups
