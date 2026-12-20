class Solution:
    def evaluateTree(self, root):
        def evaluate(node):
            if node.left is None:
                return bool(node.val)
            if node.val == 2:
                return evaluate(node.left) or evaluate(node.right)
            return evaluate(node.left) and evaluate(node.right)

        return evaluate(root)
