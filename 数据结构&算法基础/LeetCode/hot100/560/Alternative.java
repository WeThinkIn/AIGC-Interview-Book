class Solution {
    public int subarraySum(int[] nums, int k) {
        int size = 4;
        while (size < 2 * (nums.length + 1))
            size *= 2;
        int[] keys = new int[size], freq = new int[size];
        int mask = size - 1, sum = 0, ans = 0;
        freq[0] = 1;
        for (int x : nums) {
            sum += x;
            int want = sum - k;
            int h = want * 0x9e3779b9;
            int pos = (h ^ (h >>> 16)) & mask;
            while (freq[pos] != 0 && keys[pos] != want)
                pos = (pos + 1) & mask;
            ans += freq[pos];
            h = sum * 0x9e3779b9;
            pos = (h ^ (h >>> 16)) & mask;
            while (freq[pos] != 0 && keys[pos] != sum)
                pos = (pos + 1) & mask;
            keys[pos] = sum;
            freq[pos]++;
        }
        return ans;
    }
}
