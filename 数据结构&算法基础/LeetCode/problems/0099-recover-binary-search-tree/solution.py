class Solution:
    def recoverTree(self, root) -> None:
        first = second = previous = None
        node = root
        while node:
            if node.left:
                pred = node.left
                while pred.right and pred.right is not node:
                    pred = pred.right
                if pred.right is None:
                    pred.right = node
                    node = node.left
                    continue
                pred.right = None
            if previous and previous.val > node.val:
                if first is None:
                    first = previous
                second = node
            previous = node
            node = node.right
        first.val, second.val = second.val, first.val
