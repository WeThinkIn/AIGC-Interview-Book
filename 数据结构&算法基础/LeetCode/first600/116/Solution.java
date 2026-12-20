class Solution {
    public Node connect(Node root) {
        for (Node left = root; left != null && left.left != null; left = left.left) {
            for (Node p = left; p != null; p = p.next) {
                p.left.next = p.right;
                p.right.next = p.next == null ? null : p.next.left;
            }
        }
        return root;
    }
}
