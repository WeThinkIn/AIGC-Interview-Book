class Solution {
    private void scan(TreeNode node, int depth, List<Integer> result) {
        if (node == null) return;
        if (depth == result.size()) result.add(node.val);
        scan(node.right, depth + 1, result);
        scan(node.left, depth + 1, result);
    }
    public List<Integer> rightSideView(TreeNode root) {
        List<Integer> result = new ArrayList<>();
        scan(root, 0, result);
        return result;
    }
}
