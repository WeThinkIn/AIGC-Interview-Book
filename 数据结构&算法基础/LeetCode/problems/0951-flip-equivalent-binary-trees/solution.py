class Solution:
    def flipEquiv(self, root1, root2):
        stack = [(root1, root2)]
        while stack:
            a, b = stack.pop()
            if a is b:
                continue
            if not a or not b or a.val != b.val:
                return False
            left_a = a.left.val if a.left else None
            left_b = b.left.val if b.left else None
            if left_a == left_b:
                stack.append((a.left, b.left))
                stack.append((a.right, b.right))
            else:
                stack.append((a.left, b.right))
                stack.append((a.right, b.left))
        return True
