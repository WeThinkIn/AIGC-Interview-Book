class Solution {
    public int majorityElement(int[] nums) {
        int x = nums[0], count = 0, half = nums.length / 2;
        for (int i = 0; i < nums.length; i++) {
            if (nums[i] == x && ++count > half) return x;
            if (count + nums.length - i - 1 <= half) break;
        }
        int balance = 0;
        for (int v : nums) {
            if (balance == 0) x = v;
            balance += v == x ? 1 : -1;
        }
        return x;
    }
}
