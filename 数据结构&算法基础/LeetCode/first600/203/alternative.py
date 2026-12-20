class Solution:
    def removeElements(self, head, val):
        while head and head.val == val:
            head = head.next
        if not head:
            return None
        tail = head
        p = head.next
        while p:
            if p.val != val:
                tail.next = p
                tail = p
            p = p.next
        tail.next = None
        return head
