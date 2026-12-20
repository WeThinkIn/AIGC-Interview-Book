class Solution {
    public int longestConsecutive(int[] nums) {
        Set<Integer> s = new HashSet<>();
        for (int v : nums) s.add(v);
        int best = 0;
        for (int x : s) {
            if (x != Integer.MIN_VALUE && s.contains(x - 1))
                continue;
            int y = x;
            while (y != Integer.MAX_VALUE && s.contains(y + 1)) y++;
            best = Math.max(best, y - x + 1);
        }
        return best;
    }
}
