class Solution {
    public int[] getModifiedArray(int length, int[][] updates) {
        int[] ans = new int[length];
        for (int[] u : updates) {
            ans[u[0]] += u[2];
            if (u[1] + 1 < length) ans[u[1] + 1] -= u[2];
        }
        for (int i = 1; i < length; i++)
            ans[i] += ans[i - 1];
        return ans;
    }
}
