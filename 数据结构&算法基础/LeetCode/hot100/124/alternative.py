class Solution:
    def maxPathSum(self, root):
        order = []
        todo = [root]
        while todo:
            node = todo.pop()
            order.append(node)
            if node.left:
                todo.append(node.left)
            if node.right:
                todo.append(node.right)
        best = root.val
        gains = []
        for node in reversed(order):
            right = gains.pop() if node.right else 0
            left = gains.pop() if node.left else 0
            through = node.val + left + right
            if through > best:
                best = through
            one = node.val + (left if left > right else right)
            gains.append(one if one > 0 else 0)
        return best
