class Solution {
    ListNode reversePart(ListNode p) {
        ListNode last = null;
        while (p != null) {
            ListNode next = p.next;
            p.next = last;
            last = p;
            p = next;
        }
        return last;
    }

    public boolean isPalindrome(ListNode head) {
        if (head == null)
            return true;
        ListNode slow = head;
        ListNode fast = head;
        while (fast.next != null && fast.next.next != null) {
            slow = slow.next;
            fast = fast.next.next;
        }
        ListNode right = reversePart(slow.next);
        ListNode p = right;
        boolean ok = true;
        while (p != null) {
            if (p.val != head.val) {
                ok = false;
                break;
            }
            p = p.next;
            head = head.next;
        }
        slow.next = reversePart(right);
        return ok;
    }
}
