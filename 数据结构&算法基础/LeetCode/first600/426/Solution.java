class Solution {
    public Node treeToDoublyList(Node root) {
        if (root == null) return null;
        Deque<Node> st = new ArrayDeque<>();
        Node head = null, prev = null;
        while (root != null || !st.isEmpty()) {
            while (root != null) {
                st.push(root);
                root = root.left;
            }
            root = st.pop();
            if (prev == null)
                head = root;
            else {
                prev.right = root;
                root.left = prev;
            }
            prev = root;
            root = root.right;
        }
        head.left = prev;
        prev.right = head;
        return head;
    }
}
