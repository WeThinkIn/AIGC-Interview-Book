from collections import Counter


class Solution:
    def robotWithString(self, s):
        freq = Counter(s)
        low = 97
        stack = []
        out = []
        for c in s:
            stack.append(c)
            freq[c] -= 1
            while low <= 122 and not freq[chr(low)]:
                low += 1
            while stack and ord(stack[-1]) <= low:
                out.append(stack.pop())
        return "".join(out)
