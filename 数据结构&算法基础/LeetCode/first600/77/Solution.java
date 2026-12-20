class Solution {
    public List<List<Integer>> combine(int n, int k) {
        List<List<Integer>> out = new ArrayList<>();
        int[] a = new int[k];
        for (int i = 0; i < k; i++) a[i] = i + 1;
        while (true) {
            List<Integer> row = new ArrayList<>(k);
            for (int x : a) row.add(x);
            out.add(row);
            int i = k - 1;
            while (i >= 0 && a[i] == n - k + 1 + i) i--;
            if (i < 0)
                break;
            a[i]++;
            for (int j = i + 1; j < k; j++) a[j] = a[j - 1] + 1;
        }
        return out;
    }
}
