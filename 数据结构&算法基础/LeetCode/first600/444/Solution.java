class Solution {
    public boolean sequenceReconstruction(int[] nums, List<List<Integer>> sequences) {
        int n = nums.length;
        int[] pos = new int[n + 1];
        for (int i = 0; i < n; i++)
            pos[nums[i]] = i;
        boolean[] seen = new boolean[n], forced = new boolean[n];
        for (var seq : sequences) {
            int last = -2;
            for (int x : seq) {
                if (x < 1 || x > n || pos[x] <= last) return false;
                int p = pos[x];
                seen[p] = true;
                if (p == last + 1) forced[p] = true;
                last = p;
            }
        }
        for (int i = 0; i < n; i++)
            if (!seen[i] || (i > 0 && !forced[i])) return false;
        return true;
    }
}
