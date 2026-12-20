class Solution {
    public int minCut(String s) {
        int n = s.length();
        int[] cuts = new int[n + 1];
        for (int i = 0; i <= n; i++) cuts[i] = i - 1;
        for (int mid = 0; mid < n; mid++)
            for (int parity = 0; parity <= 1; parity++)
                for (int l = mid, r = mid + parity;
                    l >= 0 && r < n && s.charAt(l) == s.charAt(r); l--, r++)
                    cuts[r + 1] = Math.min(cuts[r + 1], cuts[l] + 1);
        return cuts[n];
    }
}
