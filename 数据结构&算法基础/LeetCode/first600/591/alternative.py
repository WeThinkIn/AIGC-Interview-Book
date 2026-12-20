import re


class Solution:
    def isValid(self, code):
        if not code.startswith("<") or not code.endswith(">"):
            return False
        stack = []
        i = 0
        tag = re.compile(r"<(/?)([A-Z]{1,9})>")
        while i < len(code):
            if code.startswith("<![CDATA[", i):
                if not stack:
                    return False
                end = code.find("]]>", i + 9)
                if end < 0:
                    return False
                i = end + 3
            else:
                m = tag.match(code, i)
                if m is None:
                    return False
                close, name = m.groups()
                if close:
                    if not stack or stack.pop() != name:
                        return False
                else:
                    stack.append(name)
                i = m.end()
            if not stack:
                return i == len(code)
            i = code.find("<", i)
            if i < 0:
                return False
        return False
