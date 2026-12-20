class Solution:
    def addTwoNumbers(self, l1, l2):
        s = l1.val + l2.val
        if s >= 10:
            head = tail = ListNode(s - 10)
            carry = 1
        else:
            head = tail = ListNode(s)
            carry = 0
        a, b = l1.next, l2.next
        while a and b:
            s = a.val + b.val + carry
            if s >= 10:
                tail.next = ListNode(s - 10)
                carry = 1
            else:
                tail.next = ListNode(s)
                carry = 0
            tail = tail.next
            a, b = a.next, b.next
        rest = a or b
        if carry:
            while rest and rest.val == 9:
                tail.next = ListNode(0)
                tail = tail.next
                rest = rest.next
            if not rest:
                tail.next = ListNode(1)
                return head
            tail.next = ListNode(rest.val + 1)
            tail = tail.next
            rest = rest.next
        while rest:
            tail.next = ListNode(rest.val)
            tail = tail.next
            rest = rest.next
        return head
