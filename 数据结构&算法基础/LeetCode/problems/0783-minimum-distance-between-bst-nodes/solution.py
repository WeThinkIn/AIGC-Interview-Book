class Solution:
    def minDiffInBST(self, root):
        stack = []
        prev = None
        best = float("inf")
        while root or stack:
            while root:
                stack.append(root)
                root = root.left
            root = stack.pop()
            if prev is not None:
                best = min(best, root.val - prev)
            prev = root.val
            root = root.right
        return best
