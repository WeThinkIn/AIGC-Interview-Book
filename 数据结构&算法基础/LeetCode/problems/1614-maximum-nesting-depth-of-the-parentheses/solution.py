class Solution:
    def maxDepth(self, s):
        depth = best = 0
        for c in s:
            if c == "(":
                depth += 1
                if depth > best:
                    best = depth
            elif c == ")":
                depth -= 1
        return best
