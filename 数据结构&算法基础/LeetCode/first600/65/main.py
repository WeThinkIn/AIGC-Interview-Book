class Solution:
    def isNumber(self, s: str) -> bool:
        digit = dot = exponent = False
        for i, ch in enumerate(s):
            if "0" <= ch <= "9":
                digit = True
            elif ch in "+-":
                if i and s[i - 1] not in "eE":
                    return False
            elif ch == ".":
                if exponent or dot:
                    return False
                dot = True
            elif ch in "eE":
                if exponent or not digit:
                    return False
                exponent = True
                digit = False
            else:
                return False
        return digit
