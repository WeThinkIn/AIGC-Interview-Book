class Solution {
    public int removeDuplicates(int[] nums) {
        int size = 0;
        for (int x : nums)
            if (size == 0 || nums[size - 1] != x)
                nums[size++] = x;
        return size;
    }
}
