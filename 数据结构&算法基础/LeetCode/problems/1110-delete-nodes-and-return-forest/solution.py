class Solution:
    def delNodes(self, root, to_delete):
        removed = set(to_delete)
        out = []
        if not root:
            return out
        stack = [(root, True)]
        while stack:
            node, is_root = stack.pop()
            gone = node.val in removed
            if is_root and not gone:
                out.append(node)
            if node.left:
                stack.append((node.left, gone))
                if node.left.val in removed:
                    node.left = None
            if node.right:
                stack.append((node.right, gone))
                if node.right.val in removed:
                    node.right = None
        return out
