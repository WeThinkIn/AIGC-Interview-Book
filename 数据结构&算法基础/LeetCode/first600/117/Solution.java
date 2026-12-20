class Solution {
    public Node connect(Node root) {
        Node level = root;
        Node dummy = new Node(0);
        while (level != null) {
            dummy.next = null;
            Node tail = dummy;
            for (Node p = level; p != null; p = p.next) {
                if (p.left != null) {
                    tail.next = p.left;
                    tail = tail.next;
                }
                if (p.right != null) {
                    tail.next = p.right;
                    tail = tail.next;
                }
            }
            tail.next = null;
            level = dummy.next;
        }
        return root;
    }
}
