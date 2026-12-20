class Solution {
    private void dfs(TreeNode p, int left, List<Integer> path, List<List<Integer>> out) {
        if (p == null)
            return;
        left -= p.val;
        path.add(p.val);
        if (p.left == null && p.right == null) {
            if (left == 0)
                out.add(new ArrayList<>(path));
        } else {
            dfs(p.left, left, path, out);
            dfs(p.right, left, path, out);
        }
        path.remove(path.size() - 1);
    }
    public List<List<Integer>> pathSum(TreeNode root, int targetSum) {
        List<List<Integer>> out = new ArrayList<>();
        dfs(root, targetSum, new ArrayList<>(), out);
        return out;
    }
}
