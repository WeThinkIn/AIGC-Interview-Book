class Solution:
    def swapPairs(self, head):
        if not head or not head.next:
            return head
        new_head = head.next
        tail = None
        while head and head.next:
            b = head.next
            after = b.next
            if tail:
                tail.next = b
            b.next = head
            head.next = after
            tail, head = head, after
        return new_head
