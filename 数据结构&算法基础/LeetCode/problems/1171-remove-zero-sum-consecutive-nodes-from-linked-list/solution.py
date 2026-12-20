class Solution:
    def removeZeroSumSublists(self, head):
        dummy = ListNode(0)
        dummy.next = head
        last = {}
        p = dummy
        total = 0
        while p:
            total += p.val
            last[total] = p
            p = p.next
        p = dummy
        total = 0
        while p:
            total += p.val
            p.next = last[total].next
            p = p.next
        return dummy.next
