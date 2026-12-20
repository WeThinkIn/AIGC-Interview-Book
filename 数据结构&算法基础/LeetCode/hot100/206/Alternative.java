class Solution {
    public ListNode reverseList(ListNode head) {
        if (head == null) return head;
        ListNode first = head;
        while (head.next != null) {
            ListNode move = head.next;
            head.next = move.next;
            move.next = first;
            first = move;
        }
        return first;
    }
}
