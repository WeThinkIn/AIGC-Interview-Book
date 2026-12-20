class Solution:
    def minTimeToType(self, word):
        last = ord("a")
        ans = len(word)
        for c in word:
            x = ord(c)
            d = abs(x - last)
            ans += min(d, 26 - d)
            last = x
        return ans
