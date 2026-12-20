class Solution:
    def maximumValue(self, strs):
        return max(int(s) if s.isdigit() else len(s) for s in strs)
