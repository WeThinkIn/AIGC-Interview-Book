class Solution {
    private int dfs(TreeNode p, List<List<Integer>> out) {
        if (p == null) return -1;
        int i = Math.max(dfs(p.left, out), dfs(p.right, out)) + 1;
        if (out.size() == i) out.add(new ArrayList<>());
        out.get(i).add(p.val);
        return i;
    }
    public List<List<Integer>> findLeaves(TreeNode root) {
        List<List<Integer>> out = new ArrayList<>();
        dfs(root, out);
        return out;
    }
}
