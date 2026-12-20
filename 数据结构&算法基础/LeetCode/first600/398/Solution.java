class Solution {
    private final Map<Integer, List<Integer>> pos = new HashMap<>();
    public Solution(int[] nums) {
        for (int i = 0; i < nums.length; i++)
            pos.computeIfAbsent(nums[i], k -> new ArrayList<>()).add(i);
    }
    public int pick(int target) {
        var v = pos.get(target);
        return v.get(java.util.concurrent.ThreadLocalRandom.current().nextInt(v.size()));
    }
}
