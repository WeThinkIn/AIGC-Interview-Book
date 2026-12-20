class Solution {
    public List<Integer> largestDivisibleSubset(int[] nums) {
        Arrays.sort(nums);
        int n = nums.length;
        int[] len = new int[n], parent = new int[n];
        int last = 0;
        for (int i = 0; i < n; i++) {
            len[i] = 1;
            parent[i] = -1;
            for (int j = i - 1; j >= 0; j--)
                if (len[j] + 1 > len[i] && nums[i] % nums[j] == 0) {
                    len[i] = len[j] + 1;
                    parent[i] = j;
                }
            if (len[i] > len[last]) last = i;
        }
        List<Integer> ans = new ArrayList<>();
        for (int p = last; p >= 0; p = parent[p])
            ans.add(nums[p]);
        return ans;
    }
}
