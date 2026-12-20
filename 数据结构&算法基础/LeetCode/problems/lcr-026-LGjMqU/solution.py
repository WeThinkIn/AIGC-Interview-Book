class Solution:
    def reorderList(self, head):
        if not head or not head.next:
            return
        slow = fast = head
        while fast.next and fast.next.next:
            slow = slow.next
            fast = fast.next.next
        node = slow.next
        slow.next = None
        tail = None
        while node:
            node.next, tail, node = tail, node, node.next
        node = head
        while tail:
            node.next, tail.next, node, tail = tail, node.next, node.next, tail.next
