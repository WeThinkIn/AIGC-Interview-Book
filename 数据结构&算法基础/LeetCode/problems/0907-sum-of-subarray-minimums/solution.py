class Solution:
    def sumSubarrayMins(self, arr):
        stack = []
        ending = answer = 0
        for x in arr:
            length = 1
            while stack and stack[-1][0] >= x:
                v, count = stack.pop()
                ending -= v * count
                length += count
            stack.append((x, length))
            ending += x * length
            answer += ending
        return answer % 1_000_000_007
