class Solution {
    public String largestNumber(int[] nums) {
        String[] a = new String[nums.length];
        for (int i = 0; i < nums.length; i++) a[i] = Integer.toString(nums[i]);
        Arrays.sort(a, (x, y) -> (y + x).compareTo(x + y));
        return a[0].equals("0") ? "0" : String.join("", a);
    }
}
