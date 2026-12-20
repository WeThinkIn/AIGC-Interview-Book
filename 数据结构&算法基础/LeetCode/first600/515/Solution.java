class Solution {
    public List<Integer> largestValues(TreeNode root) {
        List<Integer> out = new ArrayList<>();
        if (root == null) return out;
        Deque<TreeNode> q = new ArrayDeque<>();
        q.add(root);
        while (!q.isEmpty()) {
            int k = q.size(), best = Integer.MIN_VALUE;
            while (k-- > 0) {
                TreeNode p = q.remove();
                best = Math.max(best, p.val);
                if (p.left != null) q.add(p.left);
                if (p.right != null) q.add(p.right);
            }
            out.add(best);
        }
        return out;
    }
}
