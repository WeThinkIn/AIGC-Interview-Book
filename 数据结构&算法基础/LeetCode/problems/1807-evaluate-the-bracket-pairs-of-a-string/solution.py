class Solution:
    def evaluate(self, s, knowledge):
        values = dict(knowledge)
        out = []
        start = 0
        for i, x in enumerate(s):
            if x == "(":
                out.append(s[start:i])
                start = i + 1
            elif x == ")":
                out.append(values.get(s[start:i], "?"))
                start = i + 1
        out.append(s[start:])
        return "".join(out)
