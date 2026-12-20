class Solution:
    def convertBST(self, root):
        node = root
        stack = []
        total = 0
        while node or stack:
            while node:
                stack.append(node)
                node = node.right
            node = stack.pop()
            total += node.val
            node.val = total
            node = node.left
        return root
