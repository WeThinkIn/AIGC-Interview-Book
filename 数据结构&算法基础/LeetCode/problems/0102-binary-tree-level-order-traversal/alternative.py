class Solution:
    def levelOrder(self, root):
        layer = [root] if root else []
        result = []
        while layer:
            result.append([node.val for node in layer])
            layer = [child for node in layer for child in (node.left, node.right)
                     if child is not None]
        return result
