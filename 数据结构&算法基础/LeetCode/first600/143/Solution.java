class Solution {
    public void reorderList(ListNode head) {
        if (head == null)
            return;
        ListNode slow = head;
        ListNode fast = head;
        while (fast.next != null && fast.next.next != null) {
            slow = slow.next;
            fast = fast.next.next;
        }
        ListNode back = null;
        ListNode cur = slow.next;
        slow.next = null;
        while (cur != null) {
            ListNode p = cur.next;
            cur.next = back;
            back = cur;
            cur = p;
        }
        while (back != null) {
            ListNode a = head.next;
            ListNode b = back.next;
            head.next = back;
            back.next = a;
            head = a;
            back = b;
        }
    }
}
