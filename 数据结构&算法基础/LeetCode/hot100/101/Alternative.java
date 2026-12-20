class Solution {
    public boolean isSymmetric(TreeNode root) {
        if (root == null) return true;
        Deque<TreeNode[]> q = new ArrayDeque<>();
        q.add(new TreeNode[] {root.left, root.right});
        while (!q.isEmpty()) {
            TreeNode[] pair = q.remove();
            TreeNode a = pair[0], b = pair[1];
            if (a == b) continue;
            if (a == null || b == null || a.val != b.val) return false;
            q.add(new TreeNode[] {a.left, b.right});
            q.add(new TreeNode[] {a.right, b.left});
        }
        return true;
    }
}
