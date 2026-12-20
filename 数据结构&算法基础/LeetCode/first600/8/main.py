class Solution:
    def myAtoi(self, s: str) -> int:
        n, i = len(s), 0
        while i < n and s[i] == " ":
            i += 1
        negative = i < n and s[i] == "-"
        if i < n and s[i] in "+-":
            i += 1
        result = 0
        last = 8 if negative else 7
        while i < n and "0" <= s[i] <= "9":
            digit = ord(s[i]) - 48
            if result > 214748364 or (result == 214748364 and digit > last):
                return -2147483648 if negative else 2147483647
            result = result * 10 + digit
            i += 1
        return -result if negative else result
