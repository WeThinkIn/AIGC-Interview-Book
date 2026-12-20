public class Codec {
    public String serialize(TreeNode root) {
        if (root == null) return "";
        StringBuilder s = new StringBuilder();
        s.append(root.val);
        Deque<TreeNode> q = new ArrayDeque<>();
        q.add(root);
        while (!q.isEmpty()) {
            TreeNode p = q.remove();
            if (p.left == null)
                s.append(" #");
            else {
                s.append(' ').append(p.left.val);
                q.add(p.left);
            }
            if (p.right == null)
                s.append(" #");
            else {
                s.append(' ').append(p.right.val);
                q.add(p.right);
            }
        }
        return s.toString();
    }
    public TreeNode deserialize(String data) {
        if (data.isEmpty()) return null;
        StringTokenizer in = new StringTokenizer(data);
        TreeNode root = new TreeNode(Integer.parseInt(in.nextToken()));
        Deque<TreeNode> q = new ArrayDeque<>();
        q.add(root);
        while (!q.isEmpty()) {
            TreeNode p = q.remove();
            String a = in.nextToken(), b = in.nextToken();
            if (!a.equals("#")) q.add(p.left = new TreeNode(Integer.parseInt(a)));
            if (!b.equals("#")) q.add(p.right = new TreeNode(Integer.parseInt(b)));
        }
        return root;
    }
}
