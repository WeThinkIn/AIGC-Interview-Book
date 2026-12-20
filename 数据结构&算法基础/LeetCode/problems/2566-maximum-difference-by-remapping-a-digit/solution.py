class Solution:
    def minMaxDifference(self, num):
        s = str(num)
        x = next((c for c in s if c != "9"), "9")
        return int(s.replace(x, "9")) - int(s.replace(s[0], "0"))
