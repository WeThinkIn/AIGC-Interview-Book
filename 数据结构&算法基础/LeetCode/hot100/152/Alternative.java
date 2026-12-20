class Solution {
    public int maxProduct(int[] nums) {
        int n = nums.length, left = 1, right = 1, answer = nums[0];
        for (int i = 0; i < n; i++) {
            if (left == 0) left = 1;
            if (right == 0) right = 1;
            left *= nums[i];
            right *= nums[n - 1 - i];
            answer = Math.max(answer, Math.max(left, right));
        }
        return answer;
    }
}
