class Solution {
    public int findKthLargest(int[] nums, int k) {
        int min = nums[0], max = nums[0];
        for (int x : nums) {
            min = Math.min(min, x);
            max = Math.max(max, x);
        }
        int[] freq = new int[max - min + 1];
        for (int x : nums) freq[x - min]++;
        for (int i = freq.length - 1; i >= 0; i--)
            if ((k -= freq[i]) <= 0)
                return min + i;
        return min;
    }
}
