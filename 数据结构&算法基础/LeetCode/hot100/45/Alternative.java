class Solution {
    public int jump(int[] nums) {
        int last = nums.length - 1, l = 0, r = 0, steps = 0;
        while (r < last) {
            int next = r;
            ++steps;
            for (int i = l; i <= r; ++i) {
                if (i + nums[i] >= last) return steps;
                next = Math.max(next, i + nums[i]);
            }
            l = r + 1;
            r = next;
        }
        return steps;
    }
}
