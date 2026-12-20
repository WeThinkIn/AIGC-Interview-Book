class Solution {
    public void sortColors(int[] nums) {
        int[] counts = new int[3];
        for (int x : nums)
            counts[x]++;
        int i = 0;
        for (int color = 0; color < 3; ++color) {
            Arrays.fill(nums, i, i + counts[color], color);
            i += counts[color];
        }
    }
}
