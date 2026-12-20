class Solution:
    def oddEvenList(self, head):
        if not head or not head.next:
            return head
        odd = head
        first = even = head.next
        while even:
            nxt = even.next
            if not nxt:
                break
            odd.next = nxt
            odd = nxt
            even.next = nxt.next
            even = even.next
        odd.next = first
        return head
