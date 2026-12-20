class Solution:
    def connect(self, root):
        first = root
        while first:
            node = first
            first = tail = None
            while node:
                if node.left:
                    if tail:
                        tail.next = node.left
                    else:
                        first = node.left
                    tail = node.left
                if node.right:
                    if tail:
                        tail.next = node.right
                    else:
                        first = node.right
                    tail = node.right
                node = node.next
            if tail:
                tail.next = None
        return root
