class Solution:
    def validNumber(self, s):
        s = s.strip(" ")
        seen = dot = exp = False
        for i, ch in enumerate(s):
            if "0" <= ch <= "9":
                seen = True
            elif ch in "+-" and (i == 0 or s[i - 1] in "eE"):
                continue
            elif ch == "." and not dot and not exp:
                dot = True
            elif ch in "eE" and seen and not exp:
                exp, seen = True, False
            else:
                return False
        return seen
