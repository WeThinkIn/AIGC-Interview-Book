class Solution {
    public List<Integer> findMinHeightTrees(int n, int[][] edges) {
        if (n == 1) return Collections.singletonList(0);
        int[] deg = new int[n], link = new int[n], q = new int[n];
        int head = 0, tail = 0;
        for (int[] e : edges) {
            int a = e[0], b = e[1];
            deg[a]++;
            deg[b]++;
            link[a] ^= b;
            link[b] ^= a;
        }
        for (int i = 0; i < n; i++)
            if (deg[i] == 1) q[tail++] = i;
        while (n > 2) {
            int end = tail;
            n -= end - head;
            while (head < end) {
                int u = q[head++], v = link[u];
                link[v] ^= u;
                if (--deg[v] == 1) q[tail++] = v;
            }
        }
        List<Integer> ans = new ArrayList<>();
        while (head < tail)
            ans.add(q[head++]);
        return ans;
    }
}
