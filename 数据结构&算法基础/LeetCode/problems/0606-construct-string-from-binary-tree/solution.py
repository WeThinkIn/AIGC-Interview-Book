class Solution:
    def tree2str(self, root):
        if not root:
            return ""
        out = []
        todo = [root]
        while todo:
            p = todo.pop()
            if p is None:
                out.append(")")
                continue
            out.extend(("(", str(p.val)))
            todo.append(None)
            if p.right:
                todo.append(p.right)
                if p.left is None:
                    out.append("()")
            if p.left:
                todo.append(p.left)
        return "".join(out)[1:-1]
