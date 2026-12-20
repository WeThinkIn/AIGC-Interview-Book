class Solution {
    public List<List<Integer>> zigzagLevelOrder(TreeNode root) {
        List<List<Integer>> out = new ArrayList<>();
        if (root == null)
            return out;
        Deque<TreeNode> q = new ArrayDeque<>();
        q.add(root);
        boolean rev = false;
        while (!q.isEmpty()) {
            int n = q.size();
            Integer[] row = new Integer[n];
            for (int i = 0; i < n; i++) {
                TreeNode p = q.remove();
                row[rev ? n - 1 - i : i] = p.val;
                if (p.left != null)
                    q.add(p.left);
                if (p.right != null)
                    q.add(p.right);
            }
            out.add(Arrays.asList(row));
            rev = !rev;
        }
        return out;
    }
}
