class Solution:
    def sortList(self, head):
        def cut(start, size):
            if not start:
                return None
            for _ in range(size - 1):
                if not start.next:
                    return None
                start = start.next
            rest = start.next
            start.next = None
            return rest

        n, node = 0, head
        while node:
            n += 1
            node = node.next
        dummy = ListNode(0, head)
        width = 1
        while width < n:
            tail, cur = dummy, dummy.next
            while cur:
                a = cur
                b = cut(a, width)
                cur = cut(b, width)
                while a and b:
                    if a.val <= b.val:
                        tail.next, a = a, a.next
                    else:
                        tail.next, b = b, b.next
                    tail = tail.next
                tail.next = a or b
                while tail.next:
                    tail = tail.next
            width *= 2
        return dummy.next
