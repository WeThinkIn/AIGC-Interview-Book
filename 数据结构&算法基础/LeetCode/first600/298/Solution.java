class Solution {
    public int longestConsecutive(TreeNode root) {
        if (root == null) return 0;
        Deque<TreeNode> nodes = new ArrayDeque<>();
        Deque<Integer> lens = new ArrayDeque<>();
        nodes.push(root);
        lens.push(1);
        int ans = 0;
        while (!nodes.isEmpty()) {
            TreeNode p = nodes.pop();
            int len = lens.pop();
            ans = Math.max(ans, len);
            if (p.left != null) {
                nodes.push(p.left);
                lens.push((long) p.left.val - p.val == 1 ? len + 1 : 1);
            }
            if (p.right != null) {
                nodes.push(p.right);
                lens.push((long) p.right.val - p.val == 1 ? len + 1 : 1);
            }
        }
        return ans;
    }
}
