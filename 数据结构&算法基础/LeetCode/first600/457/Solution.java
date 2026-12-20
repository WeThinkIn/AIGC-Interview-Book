class Solution {
    private int step(int[] a, int i, boolean pos) {
        if (i < 0 || a[i] == 0 || (a[i] > 0) != pos) return -1;
        int n = a.length, j = ((i + a[i]) % n + n) % n;
        return j == i ? -1 : j;
    }
    public boolean circularArrayLoop(int[] nums) {
        int n = nums.length;
        for (int i = 0; i < n; i++) {
            if (nums[i] == 0) continue;
            boolean pos = nums[i] > 0;
            int a = i, b = i;
            while (true) {
                a = step(nums, a, pos);
                b = step(nums, step(nums, b, pos), pos);
                if (a < 0 || b < 0) break;
                if (a == b) return true;
            }
            int x = i;
            while (x >= 0 && nums[x] != 0 && (nums[x] > 0) == pos) {
                int next = step(nums, x, pos);
                nums[x] = 0;
                x = next;
            }
        }
        return false;
    }
}
