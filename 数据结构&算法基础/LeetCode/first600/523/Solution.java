class Solution {
    public boolean checkSubarraySum(int[] nums, int k) {
        Map<Integer, Integer> first = new HashMap<>();
        first.put(0, -1);
        long r = 0;
        for (int i = 0; i < nums.length; i++) {
            r = (r + nums[i]) % k;
            Integer p = first.putIfAbsent((int) r, i);
            if (p != null && i - p >= 2) return true;
        }
        return false;
    }
}
