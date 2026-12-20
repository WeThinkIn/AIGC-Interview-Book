class Solution {
    private static class Frame {
        TreeNode node;
        int used;
        Frame(TreeNode p) {
            node = p;
        }
    }
    public TreeNode str2tree(String s) {
        if (s.isEmpty()) return null;
        Deque<Frame> st = new ArrayDeque<>();
        for (int i = 0; i < s.length();) {
            char c = s.charAt(i);
            if (c == '(') {
                if (s.charAt(i + 1) == ')') {
                    st.peek().used++;
                    i += 2;
                } else
                    i++;
            } else if (c == ')') {
                st.pop();
                i++;
            } else {
                int j = i++;
                while (i < s.length() && Character.isDigit(s.charAt(i)))
                    i++;
                TreeNode node = new TreeNode(Integer.parseInt(s, j, i, 10));
                if (!st.isEmpty()) {
                    Frame f = st.peek();
                    if (f.used++ == 0)
                        f.node.left = node;
                    else
                        f.node.right = node;
                }
                st.push(new Frame(node));
            }
        }
        return st.getLast().node;
    }
}
