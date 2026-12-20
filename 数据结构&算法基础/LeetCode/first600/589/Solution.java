class Solution {
    public List<Integer> preorder(Node root) {
        List<Integer> out = new ArrayList<>();
        if (root == null) return out;
        Deque<Node> st = new ArrayDeque<>();
        st.push(root);
        while (!st.isEmpty()) {
            Node p = st.pop();
            out.add(p.val);
            if (p.children == null) continue;
            for (int i = p.children.size() - 1; i >= 0; i--)
                st.push(p.children.get(i));
        }
        return out;
    }
}
