class Solution {
    private void search(int mask, int all, List<Integer> masks, boolean[] seen, int[] best) {
        if (seen[mask]) return;
        seen[mask] = true;
        int gap = all ^ mask, cost = Integer.bitCount(mask) + Integer.bitCount(gap & ~(gap << 1));
        if (cost >= best[0]) return;
        for (int d : masks)
            if ((d & mask) == 0) {
                for (int r = d; r != 0; r &= r - 1)
                    search(mask | (r & -r), all, masks, seen, best);
                return;
            }
        best[0] = cost;
        best[1] = mask;
    }
    public String minAbbreviation(String target, String[] dictionary) {
        int n = target.length(), all = (1 << n) - 1;
        List<Integer> masks = new ArrayList<>();
        for (String word : dictionary)
            if (word.length() == n) {
                int mask = 0;
                for (int i = 0; i < n; i++)
                    if (word.charAt(i) != target.charAt(i)) mask |= 1 << i;
                masks.add(mask);
            }
        if (masks.isEmpty()) return Integer.toString(n);
        int[] best = {n, all};
        search(0, all, masks, new boolean[1 << n], best);
        StringBuilder ans = new StringBuilder();
        int run = 0;
        for (int i = 0; i < n; i++) {
            if ((best[1] >> i & 1) != 0) {
                if (run > 0) ans.append(run);
                ans.append(target.charAt(i));
                run = 0;
            } else
                run++;
        }
        if (run > 0) ans.append(run);
        return ans.toString();
    }
}
