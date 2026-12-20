class Solution:
    def lowestCommonAncestor(self, root, p, q):
        stack = [(root, False)]
        mask = {}
        while stack:
            node, done = stack.pop()
            if not done:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
                continue
            bits = mask.pop(node.left, 0) | mask.pop(node.right, 0)
            if node is p:
                bits |= 1
            if node is q:
                bits |= 2
            if bits == 3:
                return node
            mask[node] = bits
