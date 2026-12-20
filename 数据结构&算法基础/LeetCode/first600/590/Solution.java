class Solution {
    public List<Integer> postorder(Node root) {
        List<Integer> out = new ArrayList<>();
        if (root == null) return out;
        Deque<Node> st = new ArrayDeque<>();
        st.push(root);
        while (!st.isEmpty()) {
            Node p = st.pop();
            out.add(p.val);
            if (p.children == null) continue;
            for (Node c : p.children)
                st.push(c);
        }
        Collections.reverse(out);
        return out;
    }
}
