class Solution {
    public int[] topKFrequent(int[] nums, int k) {
        int lo = nums[0], hi = lo;
        for (int x : nums) {
            if (x < lo) lo = x;
            if (x > hi) hi = x;
        }
        int[] count = new int[hi - lo + 1];
        int maxFreq = 0;
        for (int x : nums)
            maxFreq = Math.max(maxFreq, ++count[x - lo]);
        int[] head = new int[maxFreq + 1], next = new int[count.length];
        for (int i = 0; i < count.length; i++) {
            int c = count[i];
            if (c == 0) continue;
            next[i] = head[c];
            head[c] = i + 1;
        }
        int[] ans = new int[k];
        int size = 0;
        for (int f = maxFreq; f > 0 && size < k; f--) {
            for (int p = head[f]; p > 0 && size < k; p = next[p - 1])
                ans[size++] = lo + p - 1;
        }
        return ans;
    }
}
