class Solution:
    def rightSideView(self, root):
        layer = [root] if root else []
        right = []
        while layer:
            right.append(layer[-1].val)
            layer = [
                child for node in layer for child in (node.left, node.right) if child
            ]
        return right
