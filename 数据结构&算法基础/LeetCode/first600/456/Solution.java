class Solution {
    public boolean find132pattern(int[] nums) {
        int mid = Integer.MIN_VALUE, top = nums.length;
        for (int i = (int) nums.length - 1; i >= 0; i--) {
            int x = nums[i];
            if (x < mid) return true;
            while (top < nums.length && nums[top] < x)
                mid = nums[top++];
            nums[--top] = x;
        }
        return false;
    }
}
