class Solution:
    def recoverTree(self, root) -> None:
        stack = []
        first = last = prev = None
        p = root
        while p or stack:
            while p:
                stack.append(p)
                p = p.left
            p = stack.pop()
            if prev and prev.val > p.val:
                if first is None:
                    first = prev
                last = p
            prev = p
            p = p.right
        if first:
            first.val, last.val = last.val, first.val
