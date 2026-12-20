class Solution:
    def addTwoNumbers(self, l1, l2):
        n = m = 0
        p, q = l1, l2
        while p:
            n += 1
            p = p.next
        while q:
            m += 1
            q = q.next
        if n < m:
            n, m, l1, l2 = m, n, l2, l1
        dummy = ListNode(0)
        safe = tail = dummy
        while l1:
            x = l1.val
            l1 = l1.next
            if n > m:
                n -= 1
            else:
                x += l2.val
                l2 = l2.next
            if x >= 10:
                x -= 10
                safe.val += 1
                p = safe.next
                while p:
                    p.val = 0
                    p = p.next
            tail.next = ListNode(x)
            tail = tail.next
            if x != 9:
                safe = tail
        return dummy if dummy.val else dummy.next
