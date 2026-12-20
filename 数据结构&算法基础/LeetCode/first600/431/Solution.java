class Codec {
    public TreeNode encode(Node root) {
        if (root == null) return null;
        TreeNode ans = new TreeNode(root.val);
        Deque<TreeNode> trees = new ArrayDeque<>();
        Deque<Node> nodes = new ArrayDeque<>();
        nodes.add(root);
        trees.add(ans);
        while (!nodes.isEmpty()) {
            Node a = nodes.remove();
            TreeNode b = trees.remove(), prev = null;
            if (a.children == null) continue;
            for (Node child : a.children) {
                TreeNode next = new TreeNode(child.val);
                if (prev == null)
                    b.left = next;
                else
                    prev.right = next;
                prev = next;
                nodes.add(child);
                trees.add(next);
            }
        }
        return ans;
    }
    public Node decode(TreeNode root) {
        if (root == null) return null;
        Node out = new Node(root.val, new ArrayList<>());
        Deque<TreeNode> trees = new ArrayDeque<>();
        Deque<Node> nodes = new ArrayDeque<>();
        trees.add(root);
        nodes.add(out);
        while (!trees.isEmpty()) {
            TreeNode a = trees.remove();
            Node b = nodes.remove();
            for (TreeNode c = a.left; c != null; c = c.right) {
                Node child = new Node(c.val, new ArrayList<>());
                b.children.add(child);
                trees.add(c);
                nodes.add(child);
            }
        }
        return out;
    }
}
