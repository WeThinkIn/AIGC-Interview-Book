class Solution {
    public int[] findPermutation(String s) {
        int n = s.length(), k = 0;
        int[] ans = new int[n + 1];
        for (int i = 0; i <= n;) {
            int j = i;
            while (j < n && s.charAt(j) == 'D')
                j++;
            for (int v = j + 1; v >= i + 1; v--)
                ans[k++] = v;
            i = j + 1;
        }
        return ans;
    }
}
