class Solution:
    def addTwoNumbers(self, l1, l2):
        dummy = tail = ListNode(0)
        carry = 0
        while l1 and l2:
            value = l1.val + l2.val + carry
            carry = 1 if value > 9 else 0
            tail.next = ListNode(value - 10 * carry)
            tail = tail.next
            l1, l2 = l1.next, l2.next
        rest = l1 or l2
        while rest:
            value = rest.val + carry
            carry = 1 if value > 9 else 0
            tail.next = ListNode(value - 10 * carry)
            tail = tail.next
            rest = rest.next
        if carry:
            tail.next = ListNode(1)
        return dummy.next
