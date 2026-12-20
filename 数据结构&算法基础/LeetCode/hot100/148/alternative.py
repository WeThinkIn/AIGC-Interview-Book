from operator import attrgetter


class Solution:
    def sortList(self, head):
        if not head or not head.next:
            return head
        order = []
        while head:
            order.append(head)
            head = head.next
        order.sort(key=attrgetter("val"))
        tail = None
        for node in reversed(order):
            node.next = tail
            tail = node
        return tail
