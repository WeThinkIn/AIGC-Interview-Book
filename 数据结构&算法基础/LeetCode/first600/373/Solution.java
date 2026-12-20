class Solution {
    public List<List<Integer>> kSmallestPairs(int[] nums1, int[] nums2, int k) {
        PriorityQueue<int[]> q = new PriorityQueue<>((a, b) -> Integer.compare(a[0], b[0]));
        for (int i = 0; i < nums1.length && i < k; i++)
            q.add(new int[] {nums1[i] + nums2[0], i, 0});
        List<List<Integer>> out = new ArrayList<>();
        while (!q.isEmpty() && k-- > 0) {
            int[] e = q.remove();
            int i = e[1], j = e[2];
            out.add(Arrays.asList(nums1[i], nums2[j]));
            if (++j < nums2.length) {
                e[0] = nums1[i] + nums2[j];
                e[2] = j;
                q.add(e);
            }
        }
        return out;
    }
}
