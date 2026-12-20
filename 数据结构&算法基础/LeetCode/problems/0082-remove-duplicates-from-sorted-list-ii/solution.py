class Solution:
    def deleteDuplicates(self, head):
        dummy = ListNode(0, head)
        tail = dummy
        while head:
            after = head.next
            while after and after.val == head.val:
                after = after.next
            if head.next is after:
                tail.next = head
                tail = head
            head = after
        tail.next = None
        return dummy.next
