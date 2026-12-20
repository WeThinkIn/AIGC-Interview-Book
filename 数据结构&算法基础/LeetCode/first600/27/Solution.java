class Solution {
    public int removeElement(int[] nums, int val) {
        int size = 0;
        for (int x : nums)
            if (x != val)
                nums[size++] = x;
        return size;
    }
}
