class Solution {
    public void flatten(TreeNode root) {
        if (root == null) return;
        Deque<TreeNode> path = new ArrayDeque<>();
        path.push(root);
        while (!path.isEmpty()) {
            TreeNode p = path.pop();
            if (p.right != null) path.push(p.right);
            if (p.left != null) path.push(p.left);
            p.left = null;
            p.right = path.peek();
        }
    }
}
