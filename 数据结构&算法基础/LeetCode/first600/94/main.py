class Solution:
    def inorderTraversal(self, root):
        result = []
        node = root
        while node:
            if node.left is None:
                result.append(node.val)
                node = node.right
                continue
            prev = node.left
            while prev.right and prev.right is not node:
                prev = prev.right
            if prev.right is None:
                prev.right = node
                node = node.left
            else:
                prev.right = None
                result.append(node.val)
                node = node.right
        return result
