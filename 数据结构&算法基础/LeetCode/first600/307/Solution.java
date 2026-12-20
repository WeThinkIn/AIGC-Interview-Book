class NumArray {
    private final int[] values, bit;
    private int prefix(int i) {
        int s = 0;
        for (; i > 0; i -= i & -i)
            s += bit[i];
        return s;
    }
    public NumArray(int[] nums) {
        values = nums.clone();
        bit = new int[nums.length + 1];
        for (int i = 1; i < bit.length; i++) {
            bit[i] += nums[i - 1];
            int p = i + (i & -i);
            if (p < bit.length) bit[p] += bit[i];
        }
    }
    public void update(int index, int val) {
        int delta = val - values[index];
        values[index] = val;
        for (int i = index + 1; i < bit.length; i += i & -i)
            bit[i] += delta;
    }
    public int sumRange(int left, int right) {
        return prefix(right + 1) - prefix(left);
    }
}
