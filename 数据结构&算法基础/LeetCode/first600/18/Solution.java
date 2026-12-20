class Solution {
    public List<List<Integer>> fourSum(int[] nums, int target) {
        Arrays.sort(nums);
        List<List<Integer>> out = new ArrayList<>();
        int n = nums.length;
        for (int i = 0; i + 3 < n; i++) {
            if (i > 0 && nums[i] == nums[i - 1])
                continue;
            for (int j = i + 1; j + 2 < n; j++) {
                if (j > i + 1 && nums[j] == nums[j - 1])
                    continue;
                long need = (long) target - nums[i] - nums[j];
                if ((long) nums[j + 1] + nums[j + 2] > need)
                    break;
                if ((long) nums[n - 2] + nums[n - 1] < need)
                    continue;
                int l = j + 1, r = n - 1;
                while (l < r) {
                    long sum = (long) nums[l] + nums[r];
                    if (sum < need)
                        l++;
                    else if (sum > need)
                        r--;
                    else {
                        int x = nums[l], y = nums[r];
                        out.add(Arrays.asList(nums[i], nums[j], x, y));
                        while (l < r && nums[l] == x) l++;
                        while (l < r && nums[r] == y) r--;
                    }
                }
            }
        }
        return out;
    }
}
