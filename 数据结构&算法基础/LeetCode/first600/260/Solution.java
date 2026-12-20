class Solution {
    public int[] singleNumber(int[] nums) {
        int bits = 0;
        for (int x : nums)
            bits ^= x;
        int low = Integer.lowestOneBit(bits), a = 0, b = 0;
        for (int x : nums)
            if ((x & low) != 0)
                a ^= x;
            else
                b ^= x;
        return new int[] {a, b};
    }
}
