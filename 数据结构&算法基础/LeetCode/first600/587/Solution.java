class Solution {
    private int cross(int[] a, int[] b, int[] c) {
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    }
    public int[][] outerTrees(int[][] trees) {
        Arrays.sort(trees,
            (a, b) -> a[0] == b[0] ? Integer.compare(a[1], b[1]) : Integer.compare(a[0], b[0]));
        int n = trees.length;
        boolean[] seen = new boolean[n];
        int[] st = new int[n];
        for (int pass = 0; pass < 2; pass++) {
            int size = 0;
            for (int i = 0; i < n; i++) {
                int p = pass == 0 ? i : n - 1 - i;
                while (size >= 2 && cross(trees[st[size - 2]], trees[st[size - 1]], trees[p]) < 0)
                    size--;
                st[size++] = p;
            }
            for (int i = 0; i < size; i++)
                seen[st[i]] = true;
        }
        List<int[]> ans = new ArrayList<>();
        for (int i = 0; i < n; i++)
            if (seen[i]) ans.add(trees[i]);
        return ans.toArray(new int[ans.size()][]);
    }
}
