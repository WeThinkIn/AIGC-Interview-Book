class Solution {
    private void emit(int[] a, long[] reach, int first, int rest, int[] path, int depth,
        List<List<Integer>> out) {
        if (rest == 0) {
            List<Integer> row = new ArrayList<>(depth);
            for (int i = 0; i < depth; i++)
                row.add(path[i]);
            out.add(row);
            return;
        }
        for (int i = first; i < a.length; i++) {
            int after = rest - a[i];
            if (after >= 0 && (reach[i] & (1L << after)) != 0) {
                path[depth] = a[i];
                emit(a, reach, i, after, path, depth + 1, out);
            }
        }
    }
    public List<List<Integer>> combinationSum(int[] candidates, int target) {
        int n = candidates.length;
        long[] reach = new long[n + 1];
        reach[n] = 1L;
        for (int i = n - 1; i >= 0; i--) {
            int x = candidates[i];
            long bits = reach[i + 1];
            for (int j = x; j <= target; j++)
                bits |= ((bits >>> (j - x)) & 1L) << j;
            reach[i] = bits;
        }
        List<List<Integer>> result = new ArrayList<>();
        if ((reach[0] & (1L << target)) != 0)
            emit(candidates, reach, 0, target, new int[target / 2], 0, result);
        return result;
    }
}
