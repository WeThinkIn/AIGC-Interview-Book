class Solution:
    def pruneTree(self, root):
        if not root:
            return None
        stack = [(root, False)]
        while stack:
            node, done = stack.pop()
            if not done:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
            else:
                if node.left and not (
                    node.left.val or node.left.left or node.left.right
                ):
                    node.left = None
                if node.right and not (
                    node.right.val or node.right.left or node.right.right
                ):
                    node.right = None
        return root if root.val or root.left or root.right else None
