class Solution:
    def addTwoNumbers(self, l1, l2):
        a = []
        b = []
        while l1:
            a.append(l1.val)
            l1 = l1.next
        while l2:
            b.append(l2.val)
            l2 = l2.next
        carry = 0
        head = None
        while a or b or carry:
            if a:
                carry += a.pop()
            if b:
                carry += b.pop()
            carry, x = divmod(carry, 10)
            head = ListNode(x, head)
        return head
