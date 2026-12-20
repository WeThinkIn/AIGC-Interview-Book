class Solution {
    public String findContestMatch(int n) {
        String[] a = new String[n];
        for (int i = 0; i < n; i++)
            a[i] = Integer.toString(i + 1);
        while (n > 1) {
            for (int i = 0; i < n / 2; i++) {
                a[i] = "(" + a[i] + "," + a[n - 1 - i] + ")";
                a[n - 1 - i] = null;
            }
            n /= 2;
        }
        return a[0];
    }
}
