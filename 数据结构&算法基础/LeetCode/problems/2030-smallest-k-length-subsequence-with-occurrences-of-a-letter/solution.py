class Solution:
    def smallestSubsequence(self, s, k, letter, repetition):
        stack = []
        left = s.count(letter)
        need = repetition
        for i, c in enumerate(s):
            while stack and stack[-1] > c and len(stack) + len(s) - i > k:
                if stack[-1] == letter and left <= need:
                    break
                need += stack.pop() == letter
            if len(stack) < k:
                if c == letter:
                    stack.append(c)
                    need -= 1
                elif k - len(stack) > need:
                    stack.append(c)
            left -= c == letter
        return "".join(stack)
