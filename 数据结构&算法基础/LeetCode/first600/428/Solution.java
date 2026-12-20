class Codec {
    public String serialize(Node root) {
        if (root == null) return "";
        StringBuilder s = new StringBuilder();
        s.append(root.val);
        Deque<Node> q = new ArrayDeque<>();
        q.add(root);
        while (!q.isEmpty()) {
            Node p = q.remove();
            s.append(' ').append(p.children == null ? 0 : p.children.size());
            if (p.children != null)
                for (Node c : p.children) {
                    s.append(' ').append(c.val);
                    q.add(c);
                }
        }
        return s.toString();
    }
    public Node deserialize(String data) {
        if (data.isEmpty()) return null;
        StringTokenizer in = new StringTokenizer(data);
        Node root = new Node(Integer.parseInt(in.nextToken()), new ArrayList<>());
        Deque<Node> q = new ArrayDeque<>();
        q.add(root);
        while (!q.isEmpty()) {
            Node p = q.remove();
            int k = Integer.parseInt(in.nextToken());
            while (k-- > 0) {
                Node child = new Node(Integer.parseInt(in.nextToken()), new ArrayList<>());
                p.children.add(child);
                q.add(child);
            }
        }
        return root;
    }
}
