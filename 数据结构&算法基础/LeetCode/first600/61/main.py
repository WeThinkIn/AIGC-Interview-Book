class Solution:
    def rotateRight(self, head, k: int):
        if head is None or head.next is None or not k:
            return head
        n, tail = 1, head
        while tail.next:
            n += 1
            tail = tail.next
        k %= n
        if not k:
            return head
        cut = head
        for _ in range(n - k - 1):
            cut = cut.next
        first = cut.next
        cut.next = None
        tail.next = head
        return first
