class Solution:
    def reverseKGroup(self, head, k: int):
        if k == 1:
            return head
        tail = sentinel = ListNode(0)
        while head:
            last = head
            prev = None
            size = 0
            while size < k and head:
                head.next, prev, head = prev, head, head.next
                size += 1
            if size < k:
                while prev:
                    prev.next, head, prev = head, prev, prev.next
                tail.next = head
                break
            tail.next = prev
            tail = last
        return sentinel.next
