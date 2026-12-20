class Solution {
    public int longestConsecutive(int[] nums) {
        int n = nums.length;
        if (n == 0) return 0;
        int[] a = nums, b = new int[n], starts = new int[256];
        for (int shift = 0; shift < 32; shift += 8) {
            Arrays.fill(starts, 0);
            for (int v : a)
                starts[((v ^ Integer.MIN_VALUE) >>> shift) & 255]++;
            int total = 0;
            for (int i = 0; i < 256; i++) {
                int c = starts[i];
                starts[i] = total;
                total += c;
            }
            for (int v : a)
                b[starts[((v ^ Integer.MIN_VALUE) >>> shift) & 255]++] = v;
            int[] old = a;
            a = b;
            b = old;
        }
        int best = 1, run = 1;
        for (int i = 1; i < n; i++) {
            if (a[i] == a[i - 1]) continue;
            if ((long) a[i] - a[i - 1] == 1)
                run++;
            else
                run = 1;
            if (run > best) best = run;
        }
        return best;
    }
}
