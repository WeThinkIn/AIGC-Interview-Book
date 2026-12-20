class Solution:
    def reverseOddLevels(self, root):
        if not root.left:
            return root
        pairs = [(root.left, root.right, True)]
        while pairs:
            a, b, odd = pairs.pop()
            if odd:
                a.val, b.val = b.val, a.val
            if a.left:
                pairs.append((a.left, b.right, not odd))
                pairs.append((a.right, b.left, not odd))
        return root
