class Solution {
    public ListNode addTwoNumbers(ListNode l1, ListNode l2) {
        ListNode dummy = new ListNode(0), tail = dummy;
        int carry = 0;
        while (l1 != null && l2 != null) {
            int sum = l1.val + l2.val + carry;
            carry = sum >= 10 ? 1 : 0;
            tail.next = new ListNode(sum - 10 * carry);
            tail = tail.next;
            l1 = l1.next;
            l2 = l2.next;
        }
        for (ListNode p = l1 == null ? l2 : l1; p != null; p = p.next) {
            int sum = p.val + carry;
            carry = sum >= 10 ? 1 : 0;
            tail.next = new ListNode(sum - 10 * carry);
            tail = tail.next;
        }
        if (carry != 0) tail.next = new ListNode(1);
        return dummy.next;
    }
}
