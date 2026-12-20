class Solution {
    public int removeDuplicates(int[] nums) {
        int w = 0;
        for (int x : nums)
            if (w < 2 || nums[w - 2] != x)
                nums[w++] = x;
        return w;
    }
}
