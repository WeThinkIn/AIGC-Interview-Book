class Solution:
    def canPlaceFlowers(self, flowerbed, n):
        i, m = 0, len(flowerbed)
        while i < m and n:
            if flowerbed[i]:
                i += 2
            elif i + 1 < m and flowerbed[i + 1]:
                i += 3
            else:
                n -= 1
                i += 2
        return n == 0
