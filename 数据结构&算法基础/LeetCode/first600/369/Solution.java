class Solution {
    public ListNode plusOne(ListNode head) {
        ListNode p = null;
        for (ListNode q = head; q != null; q = q.next)
            if (q.val != 9) p = q;
        if (p == null) {
            p = new ListNode(0);
            p.next = head;
            head = p;
        }
        p.val++;
        for (p = p.next; p != null; p = p.next)
            p.val = 0;
        return head;
    }
}
