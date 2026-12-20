class Solution {
    public Node flatten(Node head) {
        for (Node p = head; p != null; p = p.next) {
            if (p.child == null) continue;
            Node first = p.child;
            Node last = first;
            while (last.next != null)
                last = last.next;
            last.next = p.next;
            if (p.next != null) p.next.prev = last;
            first.prev = p;
            p.next = first;
            p.child = null;
        }
        return head;
    }
}
