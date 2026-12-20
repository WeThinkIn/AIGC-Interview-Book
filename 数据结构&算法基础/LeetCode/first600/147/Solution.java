class Solution {
    public ListNode insertionSortList(ListNode head) {
        if (head == null)
            return head;
        ListNode dummy = new ListNode(0, head);
        ListNode last = head;
        while (last.next != null) {
            ListNode node = last.next;
            if (last.val <= node.val) {
                last = node;
                continue;
            }
            ListNode p = dummy;
            while (p.next.val <= node.val) p = p.next;
            last.next = node.next;
            node.next = p.next;
            p.next = node;
        }
        return dummy.next;
    }
}
