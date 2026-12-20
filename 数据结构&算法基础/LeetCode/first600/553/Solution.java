class Solution {
    public String optimalDivision(int[] nums) {
        StringBuilder s = new StringBuilder();
        s.append(nums[0]);
        for (int i = 1; i < nums.length; i++) {
            s.append('/');
            if (i == 1 && nums.length > 2) s.append('(');
            s.append(nums[i]);
        }
        if (nums.length > 2) s.append(')');
        return s.toString();
    }
}
