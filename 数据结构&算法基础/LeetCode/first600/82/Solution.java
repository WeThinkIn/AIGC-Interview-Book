class Solution {
    public ListNode deleteDuplicates(ListNode head) {
        ListNode dummy = new ListNode(0, head);
        ListNode prev = dummy;
        while (head != null) {
            ListNode p = head.next;
            while (p != null && p.val == head.val) p = p.next;
            if (p == head.next)
                prev = head;
            else
                prev.next = p;
            head = p;
        }
        return dummy.next;
    }
}
