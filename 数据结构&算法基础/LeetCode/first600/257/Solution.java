class Solution {
    private void dfs(TreeNode p, StringBuilder path, List<String> out) {
        if (p == null) return;
        int len = path.length();
        if (len != 0) path.append("->");
        path.append(p.val);
        if (p.left == null && p.right == null)
            out.add(path.toString());
        else {
            dfs(p.left, path, out);
            dfs(p.right, path, out);
        }
        path.setLength(len);
    }
    public List<String> binaryTreePaths(TreeNode root) {
        List<String> out = new ArrayList<>();
        dfs(root, new StringBuilder(), out);
        return out;
    }
}
