class Solution:
    def getMaximumGenerated(self, n):
        if not n:
            return 0
        a = [0, 1]
        for i in range(2, n + 1):
            j = i // 2
            a.append(a[j] + (a[j + 1] if i % 2 else 0))
        return max(a)
