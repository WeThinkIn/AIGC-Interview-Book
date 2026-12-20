class Solution {
    public List<Integer> boundaryOfBinaryTree(TreeNode root) {
        List<Integer> out = new ArrayList<>();
        if (root == null) return out;
        out.add(root.val);
        if (root.left == null && root.right == null) return out;
        for (TreeNode p = root.left; p != null; p = p.left != null ? p.left : p.right)
            if (p.left != null || p.right != null) out.add(p.val);
        Deque<TreeNode> st = new ArrayDeque<>();
        st.push(root);
        while (!st.isEmpty()) {
            TreeNode p = st.pop();
            if (p.left == null && p.right == null) out.add(p.val);
            if (p.right != null) st.push(p.right);
            if (p.left != null) st.push(p.left);
        }
        int start = out.size();
        for (TreeNode p = root.right; p != null; p = p.right != null ? p.right : p.left)
            if (p.left != null || p.right != null) out.add(p.val);
        Collections.reverse(out.subList(start, out.size()));
        return out;
    }
}
