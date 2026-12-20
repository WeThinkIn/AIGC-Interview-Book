class Solution {
    public List<List<Integer>> threeSum(int[] nums) {
        Arrays.sort(nums);
        int n = nums.length, d = 0;
        int[] value = new int[n], freq = new int[n];
        List<List<Integer>> out = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            if (i == 0 || nums[i] != nums[i - 1]) value[d++] = nums[i];
            ++freq[d - 1];
        }
        for (int i = 0; i < d && value[i] <= 0; i++) {
            int l = i, r = d - 1;
            if (value[i] + 2 * value[r] < 0) continue;
            while (l <= r) {
                int sum = value[i] + value[l] + value[r];
                if (sum < 0)
                    ++l;
                else if (sum > 0)
                    --r;
                else {
                    int need = 1 + (l == i ? 1 : 0) + (l == r ? 1 : 0);
                    if (freq[l] >= need) out.add(Arrays.asList(value[i], value[l], value[r]));
                    l++;
                    r--;
                }
            }
        }
        return out;
    }
}
