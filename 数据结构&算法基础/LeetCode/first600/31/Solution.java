class Solution {
    public void nextPermutation(int[] nums) {
        int k = nums.length - 2;
        while (k >= 0 && nums[k] >= nums[k + 1]) k--;
        if (k >= 0) {
            int j = nums.length - 1;
            while (nums[j] <= nums[k]) j--;
            int t = nums[k];
            nums[k] = nums[j];
            nums[j] = t;
        }
        for (int l = k + 1, r = nums.length - 1; l < r; l++, r--) {
            int t = nums[l];
            nums[l] = nums[r];
            nums[r] = t;
        }
    }
}
