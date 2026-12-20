class Solution {
    public int firstMissingPositive(int[] nums) {
        int left = 0, right = nums.length;
        while (left < right) {
            int x = nums[left];
            if (x == left + 1)
                ++left;
            else if (x <= left || x > right || nums[x - 1] == x)
                nums[left] = nums[--right];
            else {
                nums[left] = nums[x - 1];
                nums[x - 1] = x;
            }
        }
        return left + 1;
    }
}
