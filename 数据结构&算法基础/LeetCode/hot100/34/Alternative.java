class Solution {
    public int[] searchRange(int[] nums, int target) {
        int lo = 0, hi = nums.length - 1;
        while (lo <= hi) {
            int mid = (lo + hi) / 2;
            if (nums[mid] < target)
                lo = mid + 1;
            else if (nums[mid] > target)
                hi = mid - 1;
            else {
                int left = mid, right = mid;
                while (lo < left) {
                    int i = (lo + left) / 2;
                    if (nums[i] == target)
                        left = i;
                    else
                        lo = i + 1;
                }
                while (right < hi) {
                    int i = (right + hi + 1) / 2;
                    if (nums[i] == target)
                        right = i;
                    else
                        hi = i - 1;
                }
                return new int[] {left, right};
            }
        }
        return new int[] {-1, -1};
    }
}
