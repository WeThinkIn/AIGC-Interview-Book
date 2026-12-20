class Solution:
    def getMaxLayerSum(self, root):
        order = [(root, 0)]
        sums, counts = [], []
        for node, d in order:
            if d == len(sums):
                sums.append(0)
                counts.append(0)
            sums[d] += node.val
            counts[d] += 1
            if node.left:
                order.append((node.left, d + 1))
            if node.right:
                order.append((node.right, d + 1))
        best = max(sums)
        partial = {}
        for node, d in reversed(order):
            children = [v for v in (node.left, node.right) if v]
            if children:
                levels, dirty = partial.pop(children[0])
            else:
                levels, dirty = [], 0
            if len(children) == 2:
                small, k = partial.pop(children[1])
                if len(levels) < len(small):
                    levels, small, dirty = small, levels, k
                for j in range(1, len(small) + 1):
                    levels[-j][0] += small[-j][0]
                    levels[-j][1] += small[-j][1]
                dirty = max(dirty, len(small))
            levels.append([sum(v.val for v in children) - node.val, len(children) - 1])
            dirty += 1
            if len(children) < 2:
                for j in range(dirty):
                    gain, delta = levels[-1 - j]
                    if counts[d + j] + delta > 0:
                        best = max(best, sums[d + j] + gain)
                dirty = 0
            partial[node] = levels, dirty
        return best
