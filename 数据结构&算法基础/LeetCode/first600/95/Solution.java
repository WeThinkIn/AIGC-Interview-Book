class Solution {
    private List<TreeNode> build(int l, int r) {
        List<TreeNode> out = new ArrayList<>();
        if (l > r) {
            out.add(null);
            return out;
        }
        for (int i = l; i <= r; i++) {
            List<TreeNode> left = build(l, i - 1), right = build(i + 1, r);
            for (TreeNode a : left)
                for (TreeNode b : right) out.add(new TreeNode(i, a, b));
        }
        return out;
    }
    public List<TreeNode> generateTrees(int n) {
        return build(1, n);
    }
}
