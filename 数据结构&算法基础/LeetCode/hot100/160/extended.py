class Solution:
    def getIntersectionNode(self, headA, headB):
        a, b = headA, headB
        while a and b:
            if a is b:
                return a
            a, b = a.next, b.next
        if a is b:
            return None
        if b:
            a = b
            headA, headB = headB, headA
        while a:
            a, headA = a.next, headA.next
        while headA is not headB:
            headA, headB = headA.next, headB.next
        return headA
