class Solution {
    public int maxDepth(TreeNode root) {
        if (root == null)
            return 0;
        Deque<TreeNode> q = new ArrayDeque<>();
        q.add(root);
        int depth = 0;
        while (!q.isEmpty()) {
            depth++;
            for (int n = q.size(); n > 0; n--) {
                TreeNode x = q.remove();
                if (x.left != null)
                    q.add(x.left);
                if (x.right != null)
                    q.add(x.right);
            }
        }
        return depth;
    }
}
