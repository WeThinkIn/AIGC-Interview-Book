class Solution {
    public boolean splitArray(int[] nums) {
        int n = nums.length;
        int[] s = new int[n + 1];
        for (int i = 0; i < n; i++)
            s[i + 1] = s[i] + nums[i];
        for (int j = 3; j < n - 3; j++) {
            Set<Integer> valid = new HashSet<>();
            for (int i = 1; i < j - 1; i++)
                if (s[i] == s[j] - s[i + 1]) valid.add(s[i]);
            for (int k = j + 2; k < n - 1; k++) {
                int v = s[k] - s[j + 1];
                if (v == s[n] - s[k + 1] && valid.contains(v)) return true;
            }
        }
        return false;
    }
}
