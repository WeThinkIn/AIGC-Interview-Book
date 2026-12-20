class Solution:
    def numberOfWeakCharacters(self, properties):
        order = sorted(properties, key=lambda p: (-p[0], p[1]))
        ans = best = 0
        for _, v in order:
            if v < best:
                ans += 1
            else:
                best = v
        return ans
