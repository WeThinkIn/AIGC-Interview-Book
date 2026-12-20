class NumArray {
    private final long[] prefix;
    public NumArray(int[] nums) {
        prefix = new long[nums.length + 1];
        for (int i = 0; i < nums.length; i++)
            prefix[i + 1] = prefix[i] + nums[i];
    }
    public int sumRange(int left, int right) {
        return (int) (prefix[right + 1] - prefix[left]);
    }
}
