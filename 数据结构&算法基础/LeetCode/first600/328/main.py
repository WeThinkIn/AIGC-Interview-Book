class Solution:
    def oddEvenList(self, head):
        if not head:
            return None
        odd = head
        even = first_even = head.next
        while even and even.next:
            odd.next = even.next
            odd = odd.next
            even.next = odd.next
            even = even.next
        odd.next = first_even
        return head
