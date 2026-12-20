class Solution {
    private static class Node {
        Node parent = this;
        int size = 1;
        double w = 1;
    }
    private Node find(Node x) {
        if (x.parent != x) {
            Node p = x.parent;
            x.parent = find(p);
            x.w *= p.w;
        }
        return x.parent;
    }
    public double[] calcEquation(
        List<List<String>> equations, double[] values, List<List<String>> queries) {
        Map<String, Node> nodes = new HashMap<>();
        for (int i = 0; i < values.length; i++) {
            var e = equations.get(i);
            Node x = nodes.computeIfAbsent(e.get(0), v -> new Node()),
                 y = nodes.computeIfAbsent(e.get(1), v -> new Node());
            Node a = find(x), b = find(y);
            if (a == b) continue;
            double ratio = values[i] * y.w / x.w;
            if (a.size > b.size) {
                Node t = a;
                a = b;
                b = t;
                ratio = 1 / ratio;
            }
            a.parent = b;
            a.w = ratio;
            b.size += a.size;
        }
        double[] ans = new double[queries.size()];
        int i = 0;
        for (var q : queries) {
            Node x = nodes.get(q.get(0)), y = nodes.get(q.get(1));
            ans[i++] = (x == null || y == null || find(x) != find(y)) ? -1 : x.w / y.w;
        }
        return ans;
    }
}
