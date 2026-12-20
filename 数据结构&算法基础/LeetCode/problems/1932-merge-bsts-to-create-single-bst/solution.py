class Solution:
    def canMerge(self, trees):
        roots = {r.val: r for r in trees}
        children = {c.val for r in trees for c in (r.left, r.right) if c}
        choices = roots.keys() - children
        if len(choices) != 1:
            return None
        root = roots.pop(choices.pop())
        stack = [(root, 0, 50001)]
        while stack:
            node, lo, hi = stack.pop()
            x = node.val
            if not lo < x < hi:
                return None
            if not node.left and not node.right and x in roots:
                new = roots.pop(x)
                node.left, node.right = new.left, new.right
            if node.left:
                stack.append((node.left, lo, x))
            if node.right:
                stack.append((node.right, x, hi))
        return None if roots else root
