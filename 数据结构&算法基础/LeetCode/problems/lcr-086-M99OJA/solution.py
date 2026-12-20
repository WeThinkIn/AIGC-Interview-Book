class Solution:
    def partition(self, s):
        n = len(s)
        endings = [[] for _ in s]
        for center in range(n):
            for lo, hi in ((center, center), (center, center + 1)):
                while lo >= 0 and hi < n and s[lo] == s[hi]:
                    endings[lo].append(hi + 1)
                    lo -= 1
                    hi += 1
        result, path = [], []

        def visit(start):
            if start == n:
                result.append(path.copy())
                return
            for end in endings[start]:
                path.append(s[start:end])
                visit(end)
                path.pop()

        visit(0)
        return result
