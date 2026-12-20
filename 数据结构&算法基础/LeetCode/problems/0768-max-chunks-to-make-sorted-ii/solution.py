class Solution:
    def maxChunksToSorted(self, arr):
        stack = []
        for x in arr:
            if stack and stack[-1] > x:
                peak = stack.pop()
                while stack and stack[-1] > x:
                    stack.pop()
                stack.append(peak)
            else:
                stack.append(x)
        return len(stack)
