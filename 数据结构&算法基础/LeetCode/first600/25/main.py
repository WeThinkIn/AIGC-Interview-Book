class Solution:
    def reverseKGroup(self, head, k: int):
        if k == 1:
            return head
        before = dummy = ListNode(0, head)
        while True:
            end = before
            for _ in range(k):
                end = end.next
                if end is None:
                    return dummy.next
            after = end.next
            prev, cur = after, before.next
            while cur is not after:
                following = cur.next
                cur.next = prev
                prev, cur = cur, following
            tail = before.next
            before.next = end
            before = tail
