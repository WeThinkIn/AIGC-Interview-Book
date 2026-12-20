class Solution {
    public ListNode partition(ListNode head, int x) {
        ListNode small = new ListNode(), large = new ListNode(), a = small, b = large;
        while (head != null) {
            if (head.val < x) {
                a.next = head;
                a = head;
            } else {
                b.next = head;
                b = head;
            }
            head = head.next;
        }
        b.next = null;
        a.next = large.next;
        return small.next;
    }
}
