class Solution {
    public Node cloneGraph(Node node) {
        if (node == null)
            return null;
        Map<Node, Node> copy = new IdentityHashMap<>();
        Deque<Node> q = new ArrayDeque<>();
        copy.put(node, new Node(node.val));
        q.add(node);
        while (!q.isEmpty()) {
            Node u = q.remove(), p = copy.get(u);
            for (Node v : u.neighbors) {
                if (!copy.containsKey(v)) {
                    copy.put(v, new Node(v.val));
                    q.add(v);
                }
                p.neighbors.add(copy.get(v));
            }
        }
        return copy.get(node);
    }
}
