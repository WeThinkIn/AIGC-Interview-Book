class Solution {
    public List<Integer> countSmaller(int[] nums) {
        int[] bit = new int[20002];
        Integer[] out = new Integer[nums.length];
        for (int i = nums.length - 1; i >= 0; i--) {
            int k = nums[i] + 10001, total = 0;
            for (int j = k - 1; j > 0; j -= j & -j)
                total += bit[j];
            out[i] = total;
            for (int j = k; j < bit.length; j += j & -j)
                bit[j]++;
        }
        return Arrays.asList(out);
    }
}
