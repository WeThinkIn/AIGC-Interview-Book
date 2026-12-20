class Solution {
    public ListNode getIntersectionNode(ListNode headA, ListNode headB) {
        int delta = 0;
        for (ListNode p = headA; p != null; p = p.next)
            delta++;
        for (ListNode p = headB; p != null; p = p.next)
            delta--;
        while (delta > 0) {
            headA = headA.next;
            delta--;
        }
        while (delta < 0) {
            headB = headB.next;
            delta++;
        }
        while (headA != headB) {
            headA = headA.next;
            headB = headB.next;
        }
        return headA;
    }
}
