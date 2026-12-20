class Solution:
    def deleteDuplicates(self, head):
        dummy = prev = ListNode(0, head)
        while head and head.next:
            if head.val != head.next.val:
                prev, head = head, head.next
                continue
            duplicated = head.val
            while head and head.val == duplicated:
                head = head.next
            prev.next = head
        return dummy.next
