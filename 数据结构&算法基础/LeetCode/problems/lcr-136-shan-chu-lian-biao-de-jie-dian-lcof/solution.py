class Solution:
    def deleteNode(self, head, val):
        if not head or head.val == val:
            return head.next if head else None
        p = head
        while p.next and p.next.val != val:
            p = p.next
        if p.next:
            p.next = p.next.next
        return head
