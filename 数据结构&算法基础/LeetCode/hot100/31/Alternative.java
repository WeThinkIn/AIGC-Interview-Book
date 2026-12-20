class Solution {
    public void nextPermutation(int[] nums) {
        int n = nums.length, start = n - 1;
        while (start > 0 && nums[start - 1] >= nums[start])
            start--;
        for (int l = start, r = n - 1; l < r; l++, r--) {
            int t = nums[l];
            nums[l] = nums[r];
            nums[r] = t;
        }
        if (start == 0) return;
        int x = nums[start - 1], lo = start, hi = n - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (nums[mid] <= x)
                lo = mid + 1;
            else
                hi = mid;
        }
        nums[start - 1] = nums[lo];
        nums[lo] = x;
    }
}
