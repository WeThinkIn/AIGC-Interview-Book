class Solution {
    public ListNode rotateRight(ListNode head, int k) {
        if (head == null || k == 0)
            return head;
        int n = 1;
        ListNode last = head;
        while (last.next != null) {
            last = last.next;
            n++;
        }
        k %= n;
        if (k == 0)
            return head;
        last.next = head;
        int steps = n - k;
        while (steps-- > 0) last = last.next;
        head = last.next;
        last.next = null;
        return head;
    }
}
