class Solution:
    def boundaryOfBinaryTree(self, root):
        if not root:
            return []
        out = [root.val]
        node = root.left
        while node and (node.left or node.right):
            out.append(node.val)
            node = node.left or node.right
        stack = [c for c in (root.right, root.left) if c]
        while stack:
            node = stack.pop()
            if not node.left and not node.right:
                out.append(node.val)
            if node.right:
                stack.append(node.right)
            if node.left:
                stack.append(node.left)
        right = []
        node = root.right
        while node and (node.left or node.right):
            right.append(node.val)
            node = node.right or node.left
        out.extend(reversed(right))
        return out
