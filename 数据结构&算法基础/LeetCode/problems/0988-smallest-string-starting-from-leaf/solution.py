class Solution:
    def smallestFromLeaf(self, root):
        best = None
        path = []
        stack = [(root, 0)]
        while stack:
            p, h = stack.pop()
            del path[h:]
            path.append(chr(97 + p.val))
            if not p.left and not p.right:
                s = "".join(reversed(path))
                if best is None or s < best:
                    best = s
            if p.left:
                stack.append((p.left, h + 1))
            if p.right:
                stack.append((p.right, h + 1))
        return best
