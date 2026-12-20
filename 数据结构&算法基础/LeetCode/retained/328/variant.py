class Solution:
    def oddEvenList(self, head):
        if not head or not head.next:
            return head
        odd = head
        even = begin = head.next
        p = even.next
        while p and p.next:
            q = p.next
            odd.next, even.next = p, q
            odd, even = p, q
            p = q.next
        if p:
            odd.next = p
            odd = p
        even.next = None
        odd.next = begin
        return head
