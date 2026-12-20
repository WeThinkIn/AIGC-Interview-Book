class Solution:
    def triangleNumber(self, nums):
        a = sorted(nums)
        total = 0
        for k in range(len(a) - 1, 1, -1):
            i, j = 0, k - 1
            c = a[k]
            while i < j:
                if a[i] + a[j] > c:
                    total += j - i
                    j -= 1
                else:
                    i += 1
        return total
