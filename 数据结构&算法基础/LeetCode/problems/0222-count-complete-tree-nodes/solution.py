class Solution:
    def countNodes(self, root):
        def height(node):
            h = 0
            while node:
                h += 1
                node = node.left
            return h

        ans = 0
        h = height(root)
        while root:
            if height(root.right) == h - 1:
                ans += 1 << (h - 1)
                root = root.right
            else:
                ans += 1 << (h - 2)
                root = root.left
            h -= 1
        return ans
