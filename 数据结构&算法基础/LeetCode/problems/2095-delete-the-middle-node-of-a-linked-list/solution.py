class Solution:
    def deleteMiddle(self, head):
        if not head.next:
            return None
        prev = head
        fast = head.next.next
        while fast and fast.next:
            prev = prev.next
            fast = fast.next.next
        prev.next = prev.next.next
        return head
