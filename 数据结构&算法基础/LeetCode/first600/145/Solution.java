class Solution {
    public List<Integer> postorderTraversal(TreeNode root) {
        List<Integer> out = new ArrayList<>();
        Deque<TreeNode> stack = new ArrayDeque<>();
        if (root != null)
            stack.push(root);
        while (!stack.isEmpty()) {
            TreeNode p = stack.pop();
            out.add(p.val);
            if (p.left != null)
                stack.push(p.left);
            if (p.right != null)
                stack.push(p.right);
        }
        Collections.reverse(out);
        return out;
    }
}
