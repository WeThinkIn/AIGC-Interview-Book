class Solution:
    def rearrangeString(self, s, x, y):
        return y * s.count(y) + s.replace(y, "")
