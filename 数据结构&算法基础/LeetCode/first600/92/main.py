class Solution:
    def reverseBetween(self, head, left: int, right: int):
        if left == right:
            return head
        dummy = ListNode(0, head)
        before = dummy
        for _ in range(left - 1):
            before = before.next
        tail = before.next
        for _ in range(right - left):
            node = tail.next
            tail.next = node.next
            node.next = before.next
            before.next = node
        return dummy.next
