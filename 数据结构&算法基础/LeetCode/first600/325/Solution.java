class Solution {
    public int maxSubArrayLen(int[] nums, int k) {
        Map<Long, Integer> first = new HashMap<>();
        first.put(0L, -1);
        long s = 0;
        int ans = 0;
        for (int i = 0; i < nums.length; i++) {
            s += nums[i];
            Integer j = first.get(s - k);
            if (j != null) ans = Math.max(ans, i - j);
            first.putIfAbsent(s, i);
        }
        return ans;
    }
}
