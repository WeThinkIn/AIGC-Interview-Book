class Solution {
    public int findMaximumXOR(int[] nums) {
        int ans = 0, mask = 0;
        Set<Integer> seen = new HashSet<>();
        for (int bit = 30; bit >= 0; bit--) {
            mask |= 1 << bit;
            int candidate = ans | (1 << bit);
            seen.clear();
            for (int x : nums) {
                int value = x & mask;
                if (seen.contains(value ^ candidate)) {
                    ans = candidate;
                    break;
                }
                seen.add(value);
            }
        }
        return ans;
    }
}
