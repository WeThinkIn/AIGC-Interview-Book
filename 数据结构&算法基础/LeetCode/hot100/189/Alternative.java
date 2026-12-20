class Solution {
    public void rotate(int[] nums, int k) {
        int n = nums.length;
        k %= n;
        if (k == 0) return;
        int moved = 0;
        for (int start = 0; moved < n; start++) {
            int i = start, v = nums[start];
            do {
                i += k;
                if (i >= n) i -= n;
                int previous = nums[i];
                nums[i] = v;
                v = previous;
                ++moved;
            } while (i != start);
        }
    }
}
