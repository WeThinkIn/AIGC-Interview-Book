class Solution:
    def myAtoi(self, s):
        s = s.lstrip(" ")
        negative = s.startswith("-")
        if s.startswith(("-", "+")):
            s = s[1:]
        s = s.lstrip("0")
        value = 0
        for ch in s[:11]:
            if not "0" <= ch <= "9":
                break
            value = value * 10 + ord(ch) - 48
        if negative:
            return -min(value, 2147483648)
        return min(value, 2147483647)
