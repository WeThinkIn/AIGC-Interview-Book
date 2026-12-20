class Solution:
    def isValid(self, code):
        stack = []
        i = 0
        while i < len(code):
            if i and not stack:
                return False
            if code.startswith("<![CDATA[", i):
                if not stack:
                    return False
                end = code.find("]]>", i + 9)
                if end < 0:
                    return False
                i = end + 3
            elif code[i] == "<":
                closing = code.startswith("</", i)
                start = i + 1 + closing
                end = code.find(">", start, start + 10)
                if end <= start:
                    return False
                name = code[start:end]
                if not all("A" <= c <= "Z" for c in name):
                    return False
                if closing:
                    if not stack or stack.pop() != name:
                        return False
                else:
                    stack.append(name)
                i = end + 1
            elif not stack:
                return False
            else:
                i += 1
        return i > 0 and not stack
