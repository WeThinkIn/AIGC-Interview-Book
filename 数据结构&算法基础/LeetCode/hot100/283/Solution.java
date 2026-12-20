class Solution {
    public void moveZeroes(int[] nums) {
        int w = 0;
        for (int x : nums)
            if (x != 0)
                nums[w++] = x;
        while (w < nums.length) nums[w++] = 0;
    }
}
