class Solution:
    def swapPairs(self, head):
        prev = dummy = ListNode(0, head)
        while prev.next and prev.next.next:
            first = prev.next
            second = first.next
            first.next = second.next
            second.next = first
            prev.next = second
            prev = first
        return dummy.next
