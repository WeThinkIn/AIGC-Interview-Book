class Solution {
    public int findKthLargest(int[] nums, int k) {
        int lo = 0, hi = nums.length - 1, index = k - 1;
        while (lo < hi) {
            int pivot = nums[java.util.concurrent.ThreadLocalRandom.current().nextInt(lo, hi + 1)];
            int a = lo, b = hi, i = lo;
            while (i <= b) {
                if (nums[i] > pivot) {
                    int x = nums[i];
                    nums[i++] = nums[a];
                    nums[a++] = x;
                } else if (nums[i] < pivot) {
                    int x = nums[i];
                    nums[i] = nums[b];
                    nums[b--] = x;
                } else
                    i++;
            }
            if (index < a)
                hi = a - 1;
            else if (index > b)
                lo = b + 1;
            else
                return pivot;
        }
        return nums[lo];
    }
}
