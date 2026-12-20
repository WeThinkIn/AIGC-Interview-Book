class Solution {
    public int[] intersect(int[] nums1, int[] nums2) {
        int[] count = new int[1001];
        for (int x : nums1)
            count[x]++;
        int k = 0;
        for (int x : nums2)
            if (count[x] > 0) {
                count[x]--;
                nums2[k++] = x;
            }
        return Arrays.copyOf(nums2, k);
    }
}
