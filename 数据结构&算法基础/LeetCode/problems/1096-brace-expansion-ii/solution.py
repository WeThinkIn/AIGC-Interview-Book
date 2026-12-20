class Solution:
    def braceExpansionII(self, expression):
        stack = []
        union = set()
        part = {""}
        for ch in expression:
            if ch == "{":
                stack.append((union, part))
                union = set()
                part = {""}
            elif ch == ",":
                union.update(part)
                part = {""}
            elif ch == "}":
                sub = union | part
                union, part = stack.pop()
                part = {a + b for a in part for b in sub}
            else:
                part = {a + ch for a in part}
        return sorted(union | part)
