class Solution {
    public int minDepth(TreeNode root) {
        if (root == null)
            return 0;
        Deque<TreeNode> q = new ArrayDeque<>();
        q.add(root);
        int depth = 0;
        while (!q.isEmpty()) {
            depth++;
            for (int count = q.size(); count > 0; count--) {
                TreeNode p = q.remove();
                if (p.left == null && p.right == null)
                    return depth;
                if (p.left != null)
                    q.add(p.left);
                if (p.right != null)
                    q.add(p.right);
            }
        }
        return depth;
    }
}
