class Solution:
    def beautifulBouquet(self, flowers, cnt):
        count = {}
        left = total = 0
        for right, c in enumerate(flowers):
            count[c] = count.get(c, 0) + 1
            while count[c] > cnt:
                x = flowers[left]
                count[x] -= 1
                left += 1
            total += right - left + 1
        return total
