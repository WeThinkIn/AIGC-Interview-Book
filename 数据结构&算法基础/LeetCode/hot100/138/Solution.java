class Solution {
    public Node copyRandomList(Node head) {
        for (Node p = head; p != null;) {
            Node copy = new Node(p.val);
            copy.next = p.next;
            p.next = copy;
            p = copy.next;
        }
        for (Node p = head; p != null; p = p.next.next)
            if (p.random != null)
                p.next.random = p.random.next;
        Node result = head == null ? null : head.next;
        for (Node p = head; p != null;) {
            Node copy = p.next;
            p.next = copy.next;
            copy.next = p.next == null ? null : p.next.next;
            p = p.next;
        }
        return result;
    }
}
