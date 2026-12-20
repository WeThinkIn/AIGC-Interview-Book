class Solution {
    public int[] intersection(int[] nums1, int[] nums2) {
        boolean[] seen = new boolean[1001];
        for (int x : nums1)
            seen[x] = true;
        int k = 0;
        int[] out = new int[Math.min(1001, Math.min(nums1.length, nums2.length))];
        for (int x : nums2)
            if (seen[x]) {
                out[k++] = x;
                seen[x] = false;
            }
        return Arrays.copyOf(out, k);
    }
}
