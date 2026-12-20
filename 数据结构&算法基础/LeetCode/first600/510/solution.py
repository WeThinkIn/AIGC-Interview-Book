class Solution:
    def inorderSuccessor(self, node):
        if node.right:
            node = node.right
            while node.left:
                node = node.left
            return node
        while node.parent and node is node.parent.right:
            node = node.parent
        return node.parent
