class Solution:
    def checkPalindromeFormation(self, a, b):
        def ok(x, y):
            l, r = 0, len(x) - 1
            while l < r and x[l] == y[r]:
                l += 1
                r -= 1
            if l >= r:
                return True
            p = x[l : r + 1]
            if p == p[::-1]:
                return True
            p = y[l : r + 1]
            return p == p[::-1]

        return ok(a, b) or ok(b, a)
