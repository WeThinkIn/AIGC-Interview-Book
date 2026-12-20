class Solution:
    def smallestNumber(self, pattern):
        out = []
        stack = []
        for i in range(len(pattern) + 1):
            stack.append(str(i + 1))
            if i == len(pattern) or pattern[i] == "I":
                out.extend(reversed(stack))
                stack.clear()
        return "".join(out)
