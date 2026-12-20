class Solution:
    def deserialize(self, s):
        if s[0] != "[":
            return NestedInteger(int(s))
        stack = []
        start = None
        for i, ch in enumerate(s):
            if ch == "[":
                stack.append(NestedInteger())
            elif ch in "],":
                if start is not None:
                    stack[-1].add(NestedInteger(int(s[start:i])))
                    start = None
                if ch == "]":
                    root = stack.pop()
                    if stack:
                        stack[-1].add(root)
            elif start is None:
                start = i
        return root
