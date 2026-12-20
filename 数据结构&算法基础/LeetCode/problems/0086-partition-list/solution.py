class Solution:
    def partition(self, head, x: int):
        small, large = ListNode(), ListNode()
        a, b = small, large
        while head:
            if head.val < x:
                a.next = head
                a = head
            else:
                b.next = head
                b = head
            head = head.next
        b.next = None
        a.next = large.next
        return small.next
