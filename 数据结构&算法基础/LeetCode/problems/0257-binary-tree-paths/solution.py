class Solution:
    def binaryTreePaths(self, root):
        result, path = [], []

        def visit(node):
            if node is None:
                return
            path.append(str(node.val))
            if not node.left and not node.right:
                result.append("->".join(path))
            else:
                visit(node.left)
                visit(node.right)
            path.pop()

        visit(root)
        return result
