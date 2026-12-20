class Solution:
    def isPalindrome(self, head):
        if not head or not head.next:
            return True

        def reverse(node):
            prev = None
            while node:
                after = node.next
                node.next = prev
                prev, node = node, after
            return prev

        slow = fast = head
        while fast.next and fast.next.next:
            slow = slow.next
            fast = fast.next.next
        tail = reverse(slow.next)
        a, b = head, tail
        while b and a.val == b.val:
            a, b = a.next, b.next
        slow.next = reverse(tail)
        return b is None
