class Solution {
    public int minTransfers(int[][] transactions) {
        Map<Integer, Integer> balance = new HashMap<>();
        for (int[] e : transactions) {
            balance.merge(e[0], -e[2], Integer::sum);
            balance.merge(e[1], e[2], Integer::sum);
        }
        int[] a = new int[balance.size()];
        int m = 0;
        for (int x : balance.values())
            if (x != 0) a[m++] = x;
        int limit = 1 << m;
        int[] sum = new int[limit], groups = new int[limit];
        for (int mask = 1; mask < limit; mask++) {
            int bit = mask & -mask;
            sum[mask] = sum[mask ^ bit] + a[Integer.numberOfTrailingZeros(bit)];
            int best = 0;
            for (int r = mask; r != 0; r &= r - 1)
                best = Math.max(best, groups[mask ^ (r & -r)]);
            groups[mask] = best + (sum[mask] == 0 ? 1 : 0);
        }
        return m - groups[limit - 1];
    }
}
