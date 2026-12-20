class Solution:
    def missingRolls(self, rolls, mean, n):
        total = mean * (len(rolls) + n) - sum(rolls)
        if not n <= total <= 6 * n:
            return []
        q, r = divmod(total, n)
        return [q + 1] * r + [q] * (n - r)
