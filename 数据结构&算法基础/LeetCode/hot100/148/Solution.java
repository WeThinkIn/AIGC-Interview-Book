class Solution {
    ListNode cut(ListNode p, int k) {
        if (p == null)
            return null;
        while (--k > 0 && p.next != null) p = p.next;
        ListNode next = p.next;
        p.next = null;
        return next;
    }
    public ListNode sortList(ListNode head) {
        int n = 0;
        for (ListNode p = head; p != null; p = p.next) n++;
        ListNode dummy = new ListNode(0, head);
        for (int step = 1; step < n; step *= 2) {
            ListNode tail = dummy;
            ListNode cur = tail.next;
            while (cur != null) {
                ListNode a = cur;
                ListNode b = cut(a, step);
                cur = cut(b, step);
                while (a != null && b != null) {
                    if (a.val <= b.val) {
                        tail.next = a;
                        a = a.next;
                    } else {
                        tail.next = b;
                        b = b.next;
                    }
                    tail = tail.next;
                }
                tail.next = a != null ? a : b;
                while (tail.next != null) tail = tail.next;
            }
        }
        return dummy.next;
    }
}
