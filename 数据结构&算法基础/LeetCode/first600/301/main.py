class Solution:
    def removeInvalidParentheses(self, s):
        out = []

        def trim(text, start, cut, opening, closing):
            balance = 0
            for i in range(start, len(text)):
                if text[i] == opening:
                    balance += 1
                elif text[i] == closing:
                    balance -= 1
                if balance >= 0:
                    continue
                for j in range(cut, i + 1):
                    if text[j] == closing and (j == cut or text[j - 1] != closing):
                        trim(text[:j] + text[j + 1 :], i, j, opening, closing)
                return
            if opening == "(":
                trim(text[::-1], 0, 0, ")", "(")
            else:
                out.append(text[::-1])

        trim(s, 0, 0, "(", ")")
        return out
