class Solution:
    def balanceBST(self, root):
        ordered = []
        stack = []
        node = root
        while stack or node:
            while node:
                stack.append(node)
                node = node.left
            node = stack.pop()
            ordered.append(node)
            node = node.right

        def balance(l, r):
            if l >= r:
                return None
            mid = (l + r) // 2
            node = ordered[mid]
            node.left = balance(l, mid)
            node.right = balance(mid + 1, r)
            return node

        return balance(0, len(ordered))
