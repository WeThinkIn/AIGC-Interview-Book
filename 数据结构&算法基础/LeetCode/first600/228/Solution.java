class Solution {
    public List<String> summaryRanges(int[] nums) {
        List<String> out = new ArrayList<>();
        for (int i = 0; i < nums.length;) {
            int first = nums[i++];
            while (i < nums.length && (long) nums[i] - nums[i - 1] == 1)
                ++i;
            String t = Integer.toString(first);
            if (first != nums[i - 1]) t += "->" + nums[i - 1];
            out.add(t);
        }
        return out;
    }
}
