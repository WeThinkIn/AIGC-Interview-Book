class Solution {
    public int fourSumCount(int[] nums1, int[] nums2, int[] nums3, int[] nums4) {
        Map<Integer, Integer> count = new HashMap<>();
        for (int a : nums1)
            for (int b : nums2)
                count.merge(a + b, 1, Integer::sum);
        int ans = 0;
        for (int c : nums3)
            for (int d : nums4)
                ans += count.getOrDefault(-c - d, 0);
        return ans;
    }
}
