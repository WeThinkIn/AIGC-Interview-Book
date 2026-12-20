class Solution {
    public List<List<Integer>> levelOrder(Node root) {
        List<List<Integer>> out = new ArrayList<>();
        if (root == null) return out;
        Deque<Node> q = new ArrayDeque<>();
        q.add(root);
        while (!q.isEmpty()) {
            int n = q.size();
            List<Integer> row = new ArrayList<>(n);
            while (n-- > 0) {
                Node p = q.remove();
                row.add(p.val);
                if (p.children != null) q.addAll(p.children);
            }
            out.add(row);
        }
        return out;
    }
}
