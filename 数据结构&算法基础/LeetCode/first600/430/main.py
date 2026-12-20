class Solution:
    def flatten(self, head):
        node = head
        pending = []
        while node:
            if node.child:
                if node.next:
                    pending.append(node.next)
                node.next = node.child
                node.child.prev = node
                node.child = None
            elif not node.next and pending:
                node.next = pending.pop()
                node.next.prev = node
            node = node.next
        return head
