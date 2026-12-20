class Solution:
    def generateTrees(self, n: int):
        if n == 0:
            return []
        out = []
        path = []

        def emit():
            bits = iter(path)
            vals = iter(range(1, n + 1))

            def node():
                if not next(bits):
                    return None
                left = node()
                root = TreeNode(next(vals))
                root.left = left
                root.right = node()
                return root

            out.append(node())

        def generate(left, slots):
            if not slots:
                if not left:
                    emit()
                return
            if left:
                path.append(True)
                generate(left - 1, slots + 1)
                path.pop()
            if slots > 1 or not left:
                path.append(False)
                generate(left, slots - 1)
                path.pop()

        generate(n, 1)
        return out
