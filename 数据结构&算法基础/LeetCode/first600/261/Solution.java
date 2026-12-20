class Solution {
    public boolean validTree(int n, int[][] edges) {
        if (edges.length != n - 1) return false;
        int[] p = new int[n];
        Arrays.fill(p, -1);
        int count = n;
        for (int[] e : edges) {
            int a = e[0], b = e[1];
            while (p[a] >= 0)
                a = p[a];
            while (p[b] >= 0)
                b = p[b];
            if (a == b) continue;
            if (p[a] > p[b]) {
                int t = a;
                a = b;
                b = t;
            }
            p[a] += p[b];
            p[b] = a;
            count--;
        }
        return count == 1;
    }
}
