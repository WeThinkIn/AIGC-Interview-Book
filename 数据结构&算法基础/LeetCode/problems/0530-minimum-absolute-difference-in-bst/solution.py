class Solution:
    def getMinimumDifference(self, root):
        stack = []
        previous = float("-inf")
        best = float("inf")
        while stack or root:
            while root:
                stack.append(root)
                root = root.left
            root = stack.pop()
            best = min(best, root.val - previous)
            previous = root.val
            root = root.right
        return best
