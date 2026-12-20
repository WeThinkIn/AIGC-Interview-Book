class Solution:
    def minRemoveToMakeValid(self, s):
        a = list(s)
        opens = []
        for i, c in enumerate(a):
            if c == "(":
                opens.append(i)
            elif c == ")":
                if opens:
                    opens.pop()
                else:
                    a[i] = ""
        for i in opens:
            a[i] = ""
        return "".join(a)
