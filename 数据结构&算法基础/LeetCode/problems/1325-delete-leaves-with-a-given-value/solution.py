class Solution:
    def removeLeafNodes(self, root, target):
        if not root:
            return None
        stack = [(root, False)]
        while stack:
            p, done = stack.pop()
            if not done:
                stack.append((p, True))
                if p.left:
                    stack.append((p.left, False))
                if p.right:
                    stack.append((p.right, False))
            else:
                if (
                    p.left
                    and p.left.val == target
                    and not (p.left.left or p.left.right)
                ):
                    p.left = None
                if (
                    p.right
                    and p.right.val == target
                    and not (p.right.left or p.right.right)
                ):
                    p.right = None
        return None if root.val == target and not (root.left or root.right) else root
