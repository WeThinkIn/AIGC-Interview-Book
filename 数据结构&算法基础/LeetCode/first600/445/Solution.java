class Solution {
    public ListNode addTwoNumbers(ListNode l1, ListNode l2) {
        Deque<Integer> a = new ArrayDeque<>(), b = new ArrayDeque<>();
        for (; l1 != null; l1 = l1.next)
            a.push(l1.val);
        for (; l2 != null; l2 = l2.next)
            b.push(l2.val);
        ListNode ans = null;
        int carry = 0;
        while (!a.isEmpty() || !b.isEmpty() || carry != 0) {
            if (!a.isEmpty()) carry += a.pop();
            if (!b.isEmpty()) carry += b.pop();
            ListNode p = new ListNode(carry % 10);
            p.next = ans;
            ans = p;
            carry /= 10;
        }
        return ans;
    }
}
