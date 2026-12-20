class Solution:
    def decodeString(self, s):
        stack = []
        count, parts = 0, []
        for ch in s:
            if ch.isdigit():
                count = count * 10 + int(ch)
            elif ch == "[":
                stack.append((count, parts))
                count, parts = 0, []
            elif ch == "]":
                repeat, before = stack.pop()
                before.append("".join(parts) * repeat)
                parts = before
            else:
                parts.append(ch)
        return "".join(parts)
