class Solution {
    public List<List<Integer>> verticalOrder(TreeNode root) {
        List<List<Integer>> out = new ArrayList<>();
        if (root == null) return out;
        Map<Integer, List<Integer>> cols = new HashMap<>();
        Deque<TreeNode> nodes = new ArrayDeque<>();
        Deque<Integer> ids = new ArrayDeque<>();
        int l = 0, r = 0;
        nodes.add(root);
        ids.add(0);
        while (!nodes.isEmpty()) {
            TreeNode p = nodes.remove();
            int j = ids.remove();
            cols.computeIfAbsent(j, x -> new ArrayList<>()).add(p.val);
            l = Math.min(l, j);
            r = Math.max(r, j);
            if (p.left != null) {
                nodes.add(p.left);
                ids.add(j - 1);
            }
            if (p.right != null) {
                nodes.add(p.right);
                ids.add(j + 1);
            }
        }
        for (int i = l; i <= r; i++)
            out.add(cols.get(i));
        return out;
    }
}
