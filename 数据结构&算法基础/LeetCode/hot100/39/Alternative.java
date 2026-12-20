class Solution {
    private void collect(int[] a, int i, int left, int[] path, int size, List<List<Integer>> out) {
        if (left == 0 || i == 0) {
            if (left % a[0] != 0) return;
            int copies = left / a[0];
            List<Integer> row = new ArrayList<>(size + copies);
            for (int j = 0; j < size; j++)
                row.add(path[j]);
            for (int j = 0; j < copies; j++)
                row.add(a[0]);
            out.add(row);
            return;
        }
        for (;;) {
            collect(a, i - 1, left, path, size, out);
            if (left < a[i]) break;
            left -= a[i];
            path[size++] = a[i];
        }
    }
    public List<List<Integer>> combinationSum(int[] candidates, int target) {
        Arrays.sort(candidates);
        List<List<Integer>> out = new ArrayList<>();
        collect(candidates, candidates.length - 1, target, new int[target / candidates[0]], 0, out);
        return out;
    }
}
