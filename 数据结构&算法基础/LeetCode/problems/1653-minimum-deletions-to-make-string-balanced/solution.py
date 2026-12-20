class Solution:
    def minimumDeletions(self, s):
        bs = removed = 0
        for c in s:
            if c == "b":
                bs += 1
            else:
                removed = min(removed + 1, bs)
        return removed
