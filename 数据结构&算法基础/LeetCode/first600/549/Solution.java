class Solution {
    public int longestConsecutive(TreeNode root) {
        if (root == null) return 0;
        Deque<TreeNode> st = new ArrayDeque<>();
        Map<TreeNode, int[]> dp = new IdentityHashMap<>();
        st.push(root);
        int best = 1;
        while (!st.isEmpty()) {
            TreeNode p = st.peek();
            if (p.left != null && !dp.containsKey(p.left)) {
                st.push(p.left);
                continue;
            }
            if (p.right != null && !dp.containsKey(p.right)) {
                st.push(p.right);
                continue;
            }
            st.pop();
            int up = 1, down = 1;
            for (TreeNode child : new TreeNode[] {p.left, p.right})
                if (child != null) {
                    int[] v = dp.remove(child);
                    long d = (long) child.val - p.val;
                    if (d == 1)
                        up = Math.max(up, v[0] + 1);
                    else if (d == -1)
                        down = Math.max(down, v[1] + 1);
                }
            dp.put(p, new int[] {up, down});
            best = Math.max(best, up + down - 1);
        }
        return best;
    }
}
