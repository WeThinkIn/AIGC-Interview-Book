class Solution:
    def insertionSortList(self, head):
        if not head:
            return None
        dummy = ListNode(0, head)
        tail = head
        while tail.next:
            node = tail.next
            if tail.val <= node.val:
                tail = node
                continue
            prev = dummy
            while prev.next.val <= node.val:
                prev = prev.next
            tail.next = node.next
            node.next = prev.next
            prev.next = node
        return dummy.next
