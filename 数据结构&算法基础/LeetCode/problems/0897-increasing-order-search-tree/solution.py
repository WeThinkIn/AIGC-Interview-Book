class Solution:
    def increasingBST(self, root):
        stack = []
        stub = last = TreeNode(0)
        while stack or root:
            while root:
                stack.append(root)
                root = root.left
            root = stack.pop()
            root.left = None
            last.right = root
            last = root
            root = root.right
        return stub.right
