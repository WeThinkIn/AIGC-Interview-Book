class Solution {
    public boolean canPartition(int[] nums) {
        int total = 0;
        for (int x : nums) total += x;
        if (total % 2 != 0)
            return false;
        int target = total / 2;
        long[] bits = new long[1 + (target >> 6)];
        bits[0] = 1L;
        for (int x : nums) {
            int words = x >>> 6, shift = x & 63;
            for (int i = bits.length - 1; i >= words; i--) {
                long z = bits[i - words] << shift;
                if (shift != 0 && i > words)
                    z |= bits[i - words - 1] >>> (64 - shift);
                bits[i] |= z;
            }
            if ((bits[target >>> 6] & (1L << (target & 63))) != 0)
                return true;
        }
        return false;
    }
}
