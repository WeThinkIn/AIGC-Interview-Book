class Solution:
    def reorderedPowerOf2(self, n):
        key = sorted(str(n))
        return any(sorted(str(1 << i)) == key for i in range(30))
