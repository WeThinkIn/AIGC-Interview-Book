class Solution:
    def findKthNumber(self, n, k):
        prefix = 1
        k -= 1
        while k:
            start = prefix
            width = 1
            count = 0
            while start + width - 1 <= n:
                count += width
                start *= 10
                width *= 10
            if start <= n:
                count += n - start + 1
            if count <= k:
                k -= count
                prefix += 1
            else:
                prefix *= 10
                k -= 1
        return prefix
