class Solution:
    def minimumRemoval(self, beans):
        beans.sort()
        n = len(beans)
        return sum(beans) - max(x * (n - i) for i, x in enumerate(beans))
