from collections import Counter


class Solution:
    def findFrequentTreeSum(self, root):
        if not root:
            return []
        order = [root]
        for node in order:
            if node.left:
                order.append(node.left)
            if node.right:
                order.append(node.right)
        totals = {None: 0}
        sums = []
        for node in reversed(order):
            value = node.val + totals[node.left] + totals[node.right]
            totals[node] = value
            sums.append(value)
        counts = Counter(sums)
        best = max(counts.values())
        return [v for v, f in counts.items() if f == best]
