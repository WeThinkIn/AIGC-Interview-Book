class Solution:
    def verifyTreeOrder(self, postorder):
        upper = float("inf")
        stack = []
        for x in reversed(postorder):
            if x >= upper:
                return False
            while stack and x < stack[-1]:
                upper = stack.pop()
            stack.append(x)
        return True
