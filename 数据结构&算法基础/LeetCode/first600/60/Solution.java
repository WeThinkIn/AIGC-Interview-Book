class Solution {
    public String getPermutation(int n, int k) {
        StringBuilder pool = new StringBuilder("123456789"), out = new StringBuilder();
        int fact = 1;
        for (int i = 2; i <= n; i++) fact *= i;
        --k;
        for (int i = n; i > 0; i--) {
            fact /= i;
            int index = k / fact;
            out.append(pool.charAt(index));
            pool.deleteCharAt(index);
            k %= fact;
        }
        return out.toString();
    }
}
