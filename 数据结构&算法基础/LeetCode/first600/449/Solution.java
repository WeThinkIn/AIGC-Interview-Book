public class Codec {
    public String serialize(TreeNode root) {
        if (root == null) return "";
        Deque<TreeNode> st = new ArrayDeque<>();
        st.push(root);
        StringBuilder out = new StringBuilder();
        while (!st.isEmpty()) {
            TreeNode p = st.pop();
            out.append(p.val).append(' ');
            if (p.right != null) st.push(p.right);
            if (p.left != null) st.push(p.left);
        }
        return out.toString();
    }
    public TreeNode deserialize(String data) {
        if (data.isEmpty()) return null;
        StringTokenizer in = new StringTokenizer(data);
        TreeNode root = new TreeNode(Integer.parseInt(in.nextToken()));
        Deque<TreeNode> st = new ArrayDeque<>();
        st.push(root);
        while (in.hasMoreTokens()) {
            TreeNode cur = new TreeNode(Integer.parseInt(in.nextToken())), parent = null;
            while (!st.isEmpty() && st.peek().val < cur.val)
                parent = st.pop();
            if (parent == null)
                st.peek().left = cur;
            else
                parent.right = cur;
            st.push(cur);
        }
        return root;
    }
}
