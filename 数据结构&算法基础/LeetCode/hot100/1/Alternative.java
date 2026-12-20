class Solution {
    private static int hash(int x) {
        int h = x * 0x9e3779b9;
        return h ^ (h >>> 16);
    }
    public int[] twoSum(int[] nums, int target) {
        int size = 4;
        while (size < nums.length * 2)
            size <<= 1;
        int mask = size - 1;
        int[] index = new int[size];
        for (int i = 0; i < nums.length; i++) {
            int v = nums[i], want = target - v;
            int p = hash(want) & mask;
            while (index[p] != 0) {
                int j = index[p] - 1;
                if (nums[j] == want) return new int[] {j, i};
                p = (p + 1) & mask;
            }
            p = hash(v) & mask;
            while (index[p] != 0 && nums[index[p] - 1] != v)
                p = (p + 1) & mask;
            index[p] = i + 1;
        }
        return new int[0];
    }
}
