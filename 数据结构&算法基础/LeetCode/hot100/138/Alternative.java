import java.util.IdentityHashMap;
class Solution {
    public Node copyRandomList(Node head) {
        IdentityHashMap<Node, Node> copies = new IdentityHashMap<>();
        for (Node p = head; p != null; p = p.next)
            copies.put(p, new Node(p.val));
        for (Node p = head; p != null; p = p.next) {
            Node q = copies.get(p);
            q.next = copies.get(p.next);
            q.random = copies.get(p.random);
        }
        return copies.get(head);
    }
}
