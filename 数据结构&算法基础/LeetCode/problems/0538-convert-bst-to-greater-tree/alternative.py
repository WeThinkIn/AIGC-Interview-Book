class Solution:
    def convertBST(self, root):
        node = root
        s = 0
        while node:
            if node.right:
                link = node.right
                while link.left and link.left is not node:
                    link = link.left
                if link.left is None:
                    link.left = node
                    node = node.right
                    continue
                link.left = None
            s += node.val
            node.val = s
            node = node.left
        return root
