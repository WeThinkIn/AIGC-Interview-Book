class Solution:
    def plusOne(self, head):
        dummy = ListNode(0)
        dummy.next = head
        safe = p = dummy
        while p:
            if p.val != 9:
                safe = p
            p = p.next
        safe.val += 1
        p = safe.next
        while p:
            p.val = 0
            p = p.next
        return dummy if dummy.val else head
