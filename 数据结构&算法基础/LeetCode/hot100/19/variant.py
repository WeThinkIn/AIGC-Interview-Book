class Solution:
    def removeNthFromEnd(self, head, n: int):
        p = head
        length = 0
        while p:
            length += 1
            p = p.next
        if length == n:
            return head.next
        p = head
        for _ in range(length - n - 1):
            p = p.next
        p.next = p.next.next
        return head
