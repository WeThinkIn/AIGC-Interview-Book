class Solution:
    def minimalExecTime(self, root):
        order = [root]
        for node in order:
            if node.left:
                order.append(node.left)
            if node.right:
                order.append(node.right)
        work = {None: (0, 0)}
        for node in reversed(order):
            a, x = work[node.left]
            b, y = work[node.right]
            work[node] = (a + b + node.val, max(a + b, x, y) + 2 * node.val)
        return work[root][1] / 2
