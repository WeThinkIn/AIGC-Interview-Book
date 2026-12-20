class Solution {
    public int findPairs(int[] nums, int k) {
        Map<Integer, Integer> freq = new HashMap<>();
        for (int x : nums)
            freq.merge(x, 1, Integer::sum);
        int ans = 0;
        for (var p : freq.entrySet())
            if (k == 0 ? p.getValue() >= 2 : freq.containsKey(p.getKey() + k)) ans++;
        return ans;
    }
}
