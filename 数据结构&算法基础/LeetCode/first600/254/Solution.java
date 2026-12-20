class Solution {
    private void dfs(int v, int start, List<Integer> path, List<List<Integer>> out) {
        for (int d = start; d <= v / d; d++)
            if (v % d == 0) {
                path.add(d);
                path.add(v / d);
                out.add(new ArrayList<>(path));
                path.remove(path.size() - 1);
                dfs(v / d, d, path, out);
                path.remove(path.size() - 1);
            }
    }
    public List<List<Integer>> getFactors(int n) {
        List<List<Integer>> out = new ArrayList<>();
        dfs(n, 2, new ArrayList<>(), out);
        return out;
    }
}
