class Solution {
    public int[] nextGreaterElement(int[] nums1, int[] nums2) {
        Map<Integer, Integer> next = new HashMap<>();
        int[] stack = new int[nums2.length];
        int len = 0;
        for (int i = nums2.length - 1; i >= 0; i--) {
            int x = nums2[i];
            while (len > 0 && stack[len - 1] <= x)
                len--;
            next.put(x, len == 0 ? -1 : stack[len - 1]);
            stack[len++] = x;
        }
        int[] ans = new int[nums1.length];
        for (int i = 0; i < ans.length; i++)
            ans[i] = next.get(nums1[i]);
        return ans;
    }
}
