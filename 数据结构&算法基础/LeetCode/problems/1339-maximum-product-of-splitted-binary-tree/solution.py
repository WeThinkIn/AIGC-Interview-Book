class Solution:
    def maxProduct(self, root):
        order = [root]
        for v in order:
            if v.left:
                order.append(v.left)
            if v.right:
                order.append(v.right)
        sums = {None: 0}
        for v in reversed(order):
            sums[v] = v.val + sums[v.left] + sums[v.right]
        total = sums[root]
        return max(s * (total - s) for s in sums.values()) % 1000000007
