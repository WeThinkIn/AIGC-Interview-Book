class Solution {
    public int maxDepth(Node root) {
        if (root == null) return 0;
        Deque<Node> q = new ArrayDeque<>();
        q.add(root);
        int depth = 0;
        while (!q.isEmpty()) {
            int k = q.size();
            depth++;
            while (k-- > 0) {
                Node p = q.remove();
                if (p.children != null) q.addAll(p.children);
            }
        }
        return depth;
    }
}
