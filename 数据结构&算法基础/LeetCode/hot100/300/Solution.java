class Solution {
    public int lengthOfLIS(int[] nums) {
        int[] tail = new int[nums.length];
        int n = 0;
        for (int x : nums) {
            int lo = 0, hi = n;
            while (lo < hi) {
                int mid = (lo + hi) >>> 1;
                if (tail[mid] < x)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            tail[lo] = x;
            if (lo == n)
                n++;
        }
        return n;
    }
}
