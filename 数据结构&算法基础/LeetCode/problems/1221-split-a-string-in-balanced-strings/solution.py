class Solution:
    def balancedStringSplit(self, s):
        diff = total = 0
        for c in s:
            diff += 1 if c == "L" else -1
            if not diff:
                total += 1
        return total
