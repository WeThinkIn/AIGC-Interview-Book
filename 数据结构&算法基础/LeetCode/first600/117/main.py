class Solution:
    def connect(self, root):
        start = root
        while start:
            dummy = Node()
            tail = dummy
            while start:
                if start.left:
                    tail.next = start.left
                    tail = tail.next
                if start.right:
                    tail.next = start.right
                    tail = tail.next
                start = start.next
            start = dummy.next
        return root
