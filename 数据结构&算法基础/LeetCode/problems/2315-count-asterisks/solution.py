class Solution:
    def countAsterisks(self, s):
        inside = False
        total = 0
        for c in s:
            if c == "|":
                inside = not inside
            elif c == "*" and not inside:
                total += 1
        return total
