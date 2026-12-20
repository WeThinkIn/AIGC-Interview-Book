class Solution:
    def canSeePersonsCount(self, heights):
        stack = []
        out = [0] * len(heights)
        for i in range(len(heights) - 1, -1, -1):
            x = heights[i]
            count = 0
            while stack and stack[-1] < x:
                stack.pop()
                count += 1
            out[i] = count + bool(stack)
            stack.append(x)
        return out
