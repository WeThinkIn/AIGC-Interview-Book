class Solution {
    private ListNode merge(ListNode a, ListNode b) {
        ListNode dummy = new ListNode(), p = dummy;
        while (a != null && b != null) {
            if (a.val <= b.val) {
                p.next = a;
                a = a.next;
            } else {
                p.next = b;
                b = b.next;
            }
            p = p.next;
        }
        p.next = a == null ? b : a;
        return dummy.next;
    }
    public ListNode mergeKLists(ListNode[] lists) {
        if (lists.length == 0)
            return null;
        for (int d = 1; d < lists.length; d *= 2)
            for (int i = 0; i + d < lists.length; i += 2 * d)
                lists[i] = merge(lists[i], lists[i + d]);
        return lists[0];
    }
}
