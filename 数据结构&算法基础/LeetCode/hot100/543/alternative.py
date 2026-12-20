class Solution:
    def diameterOfBinaryTree(self, root):
        if not root:
            return 0
        todo = [root]
        order = []
        while todo:
            node = todo.pop()
            order.append(node)
            if node.left:
                todo.append(node.left)
            if node.right:
                todo.append(node.right)
        depth = []
        best = 0
        for node in reversed(order):
            right = depth.pop() if node.right else 0
            left = depth.pop() if node.left else 0
            if left + right > best:
                best = left + right
            depth.append(1 + (left if left > right else right))
        return best
