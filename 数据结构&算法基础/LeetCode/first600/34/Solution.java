class Solution {
    private int first(int[] nums, int target, boolean strict) {
        int l = 0, r = nums.length;
        while (l < r) {
            int m = (l + r) >>> 1;
            if (nums[m] < target || (strict && nums[m] == target))
                l = m + 1;
            else
                r = m;
        }
        return l;
    }
    public int[] searchRange(int[] nums, int target) {
        int left = first(nums, target, false);
        if (left == nums.length || nums[left] != target)
            return new int[] {-1, -1};
        return new int[] {left, first(nums, target, true) - 1};
    }
}
