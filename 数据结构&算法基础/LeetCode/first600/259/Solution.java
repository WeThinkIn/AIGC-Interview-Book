class Solution {
    public int threeSumSmaller(int[] nums, int target) {
        Arrays.sort(nums);
        int ans = 0, n = nums.length;
        for (int i = 0; i + 2 < n; i++) {
            int l = i + 1, r = n - 1;
            while (l < r) {
                if ((long) nums[i] + nums[l] + nums[r] < target) {
                    ans += r - l;
                    l++;
                } else
                    r--;
            }
        }
        return ans;
    }
}
