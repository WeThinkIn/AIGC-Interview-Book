class Solution:
    def deleteNode(self, root, key):
        dummy = TreeNode(0)
        dummy.right = root
        parent, node = dummy, root
        while node and node.val != key:
            parent = node
            node = node.left if key < node.val else node.right
        if not node:
            return root
        if node.left and node.right:
            p, rep = node, node.right
            while rep.left:
                p, rep = rep, rep.left
            node.val = rep.val
            parent, node = p, rep
        child = node.left or node.right
        if parent.left is node:
            parent.left = child
        else:
            parent.right = child
        return dummy.right
