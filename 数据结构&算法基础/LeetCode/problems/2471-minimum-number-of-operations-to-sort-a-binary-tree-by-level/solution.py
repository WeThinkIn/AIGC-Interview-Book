class Solution:
    def minimumOperations(self, root):
        level = [root]
        total = 0
        while level:
            order = sorted(range(len(level)), key=lambda i: level[i].val)
            for i in range(len(order)):
                while order[i] != i:
                    j = order[i]
                    order[i], order[j] = order[j], order[i]
                    total += 1
            level = [v for node in level for v in (node.left, node.right) if v]
        return total
