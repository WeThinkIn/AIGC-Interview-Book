class Solution:
    def connect(self, root):
        start = root
        while start and start.left:
            node = start
            while node:
                node.left.next = node.right
                if node.next:
                    node.right.next = node.next.left
                node = node.next
            start = start.left
        return root
