class Solution {
    public List<List<Integer>> palindromePairs(String[] words) {
        int cap = 1;
        for (String w : words)
            cap += w.length();
        int[] edge = new int[cap], next = new int[cap], terminal = new int[cap], pal = new int[cap],
              id = new int[cap + words.length], link = new int[id.length];
        char[] key = new char[cap];
        int count = 0, pairs = 0;
        int[][] suffix = new int[words.length][];
        for (int j = 0; j < words.length; j++) {
            String w = words[j];
            int n = w.length();
            int[] pre = new int[n + 1], suf = new int[n + 1], rad = new int[2 * n + 1];
            suffix[j] = suf;
            int center = 0, right = 0;
            for (int i = 0; i <= 2 * n; i++) {
                int r = i < right ? Math.min(right - i, rad[2 * center - i]) : 0;
                while (i - r > 0 && i + r < 2 * n
                    && (((i - r - 1) & 1) == 0
                        || w.charAt((i - r - 1) / 2) == w.charAt((i + r + 1) / 2)))
                    r++;
                rad[i] = r;
                if (i + r > right) {
                    right = i + r;
                    center = i;
                }
                if (i == r) pre[(i + r) / 2] = 1;
                if (i + r == 2 * n) suf[(i - r) / 2] = 1;
            }
            int u = 0;
            for (int k = n; k >= 0; k--) {
                if (pre[k] != 0) {
                    id[++pairs] = j;
                    link[pairs] = pal[u];
                    pal[u] = pairs;
                }
                if (k == 0) break;
                char c = w.charAt(k - 1);
                int v = edge[u];
                while (v != 0 && key[v] != c)
                    v = next[v];
                if (v == 0) {
                    v = ++count;
                    next[v] = edge[u];
                    key[v] = c;
                    edge[u] = v;
                }
                u = v;
            }
            terminal[u] = j + 1;
        }
        List<List<Integer>> ans = new ArrayList<>();
        for (int i = 0; i < words.length; i++) {
            int u = 0;
            String w = words[i];
            for (int k = 0; k < w.length(); k++) {
                if (terminal[u] != 0 && suffix[i][k] != 0)
                    ans.add(Arrays.asList(i, terminal[u] - 1));
                int v = edge[u];
                while (v != 0 && key[v] != w.charAt(k))
                    v = next[v];
                u = v;
                if (u == 0) break;
            }
            if (u == 0 && !w.isEmpty()) continue;
            for (int p = pal[u]; p != 0; p = link[p])
                if (id[p] != i) ans.add(Arrays.asList(i, id[p]));
        }
        return ans;
    }
}
