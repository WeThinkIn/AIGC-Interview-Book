from itertools import zip_longest


class Solution:
    def leafSimilar(self, root1, root2):
        def leaves(root):
            stack = [root]
            while stack:
                p = stack.pop()
                if not p.left and not p.right:
                    yield p.val
                else:
                    if p.right:
                        stack.append(p.right)
                    if p.left:
                        stack.append(p.left)

        return all(x == y for x, y in zip_longest(leaves(root1), leaves(root2)))
