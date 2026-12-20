class Solution:
    def rob(self, root):
        order = [root]
        for node in order:
            if node.left:
                order.append(node.left)
            if node.right:
                order.append(node.right)
        dp = {None: (0, 0)}
        for node in reversed(order):
            a, b = dp[node.left]
            c, d = dp[node.right]
            skip = b + d
            dp[node] = (skip, max(skip, node.val + a + c))
        return dp[root][1]
