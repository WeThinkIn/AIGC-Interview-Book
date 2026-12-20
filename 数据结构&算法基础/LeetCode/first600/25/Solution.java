class Solution {
    public ListNode reverseKGroup(ListNode head, int k) {
        ListNode dummy = new ListNode(0, head), before = dummy;
        while (true) {
            ListNode end = before;
            for (int i = 0; i < k && end != null; i++) end = end.next;
            if (end == null)
                break;
            ListNode after = end.next, prev = after, p = before.next;
            while (p != after) {
                ListNode next = p.next;
                p.next = prev;
                prev = p;
                p = next;
            }
            ListNode tail = before.next;
            before.next = end;
            before = tail;
        }
        return dummy.next;
    }
}
