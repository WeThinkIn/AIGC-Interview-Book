class Solution:
    def sumEvenGrandparent(self, root):
        if not root:
            return 0
        stack = [root]
        ans = 0
        while stack:
            p = stack.pop()
            for c in (p.left, p.right):
                if c:
                    stack.append(c)
                    if p.val % 2 == 0:
                        if c.left:
                            ans += c.left.val
                        if c.right:
                            ans += c.right.val
        return ans
