from heapq import merge


class Solution:
    def getAllElements(self, root1, root2):
        def inorder(node):
            stack = []
            while node or stack:
                while node:
                    stack.append(node)
                    node = node.left
                node = stack.pop()
                yield node.val
                node = node.right

        return list(merge(inorder(root1), inorder(root2)))
