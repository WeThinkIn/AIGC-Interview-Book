class Solution:
    def numberOfBoomerangs(self, points):
        ans = 0
        for x, y in points:
            freq = {}
            for a, b in points:
                d = (a - x) ** 2 + (b - y) ** 2
                count = freq.get(d, 0)
                ans += 2 * count
                freq[d] = count + 1
        return ans
