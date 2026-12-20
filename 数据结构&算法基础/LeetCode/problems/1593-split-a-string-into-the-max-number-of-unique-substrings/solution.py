class Solution:
    def maxUniqueSplit(self, s):
        used = set()
        n = len(s)
        best = 0

        def visit(i):
            nonlocal best
            if len(used) + n - i <= best:
                return
            if i == n:
                best = len(used)
                return
            for j in range(i + 1, n + 1):
                part = s[i:j]
                if part not in used:
                    used.add(part)
                    visit(j)
                    used.remove(part)

        visit(0)
        return best
