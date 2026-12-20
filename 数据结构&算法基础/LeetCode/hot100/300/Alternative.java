class Solution {
    public int lengthOfLIS(int[] nums) {
        int size = 0;
        for (int x : nums) {
            if (size == 0 || x > nums[size - 1])
                nums[size++] = x;
            else {
                int pos = Arrays.binarySearch(nums, 0, size, x);
                if (pos < 0) nums[-pos - 1] = x;
            }
        }
        return size;
    }
}
