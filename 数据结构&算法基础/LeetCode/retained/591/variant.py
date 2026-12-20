class Solution:
    def isValid(self, code):
        if not code.startswith("<") or not code.endswith(">"):
            return False
        i = 0
        stack = []
        while i >= 0:
            if code.startswith("<![CDATA[", i):
                if not stack:
                    return False
                end = code.find("]]>", i + 9)
                if end < 0:
                    return False
                i = code.find("<", end + 3)
                continue
            close = code.startswith("</", i)
            left = i + 1 + close
            right = code.find(">", left, left + 10)
            if right <= left:
                return False
            name = code[left:right]
            if not (name.isascii() and name.isalpha() and name.isupper()):
                return False
            if close:
                if not stack or stack.pop() != name:
                    return False
                if not stack:
                    return right + 1 == len(code)
            else:
                stack.append(name)
            i = code.find("<", right + 1)
        return False
