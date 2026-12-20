class Solution {
    public ListNode mergeKLists(ListNode[] lists) {
        PriorityQueue<ListNode> q = new PriorityQueue<>((a, b) -> Integer.compare(a.val, b.val));
        for (ListNode h : lists)
            if (h != null) q.add(h);
        ListNode sentinel = new ListNode(0), tail = sentinel;
        while (!q.isEmpty()) {
            ListNode p = q.remove();
            if (p.next != null) q.add(p.next);
            tail.next = p;
            tail = p;
        }
        return sentinel.next;
    }
}
