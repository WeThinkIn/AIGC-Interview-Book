class BSTIterator {
    private final Deque<TreeNode> path = new ArrayDeque<>();
    private void descend(TreeNode p) {
        while (p != null) {
            path.push(p);
            p = p.left;
        }
    }
    public BSTIterator(TreeNode root) {
        descend(root);
    }
    public int next() {
        TreeNode p = path.pop();
        descend(p.right);
        return p.val;
    }
    public boolean hasNext() {
        return !path.isEmpty();
    }
}
