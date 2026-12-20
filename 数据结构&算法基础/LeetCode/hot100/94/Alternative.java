class Solution {
    public List<Integer> inorderTraversal(TreeNode root) {
        List<Integer> out = new ArrayList<>();
        Deque<TreeNode> path = new ArrayDeque<>();
        while (root != null || !path.isEmpty()) {
            while (root != null) {
                path.push(root);
                root = root.left;
            }
            root = path.pop();
            out.add(root.val);
            root = root.right;
        }
        return out;
    }
}
