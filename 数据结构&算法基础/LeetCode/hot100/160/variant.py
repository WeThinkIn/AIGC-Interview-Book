class Solution:
    def getIntersectionNode(self, headA, headB):
        a, b = headA, headB
        diff = 0
        while a:
            diff += 1
            a = a.next
        while b:
            diff -= 1
            b = b.next
        if diff < 0:
            headA, headB = headB, headA
            diff = -diff
        for _ in range(diff):
            headA = headA.next
        while headA is not headB:
            headA, headB = headA.next, headB.next
        return headA
