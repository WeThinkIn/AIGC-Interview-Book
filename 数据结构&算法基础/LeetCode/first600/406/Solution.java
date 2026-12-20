class Solution {
    public int[][] reconstructQueue(int[][] people) {
        Arrays.sort(people,
            (a, b) -> a[0] != b[0] ? Integer.compare(a[0], b[0]) : Integer.compare(b[1], a[1]));
        int n = people.length;
        int[] bit = new int[n + 1];
        for (int i = 1; i <= n; i++)
            bit[i] = i & -i;
        int[][] ans = new int[n][];
        for (int[] p : people) {
            int k = p[1], pos = 0;
            for (int d = Integer.highestOneBit(n); d > 0; d >>= 1)
                if (pos + d <= n && bit[pos + d] <= k) {
                    pos += d;
                    k -= bit[pos];
                }
            ans[pos] = p;
            for (int i = pos + 1; i <= n; i += i & -i)
                bit[i]--;
        }
        return ans;
    }
}
