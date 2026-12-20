class Solution:
    def closestKValues(self, root, target, k):
        lo = []
        hi = []
        while root:
            if root.val <= target:
                lo.append(root)
                root = root.right
            else:
                hi.append(root)
                root = root.left
        ans = []
        for _ in range(k):
            take_low = not hi or (lo and target - lo[-1].val <= hi[-1].val - target)
            q = lo if take_low else hi
            node = q.pop()
            ans.append(node.val)
            node = node.left if take_low else node.right
            while node:
                q.append(node)
                node = node.right if take_low else node.left
        return ans
