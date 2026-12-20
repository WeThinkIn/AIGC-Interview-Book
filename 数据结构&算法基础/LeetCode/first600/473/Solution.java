class Solution {
    private boolean fillSides(int[] a, int i, int[] side, int target) {
        if (i < 0) return true;
        int x = a[i];
        for (int k = 0; k < 4; k++) {
            boolean used = false;
            for (int j = 0; j < k; j++)
                if (side[k] == side[j]) used = true;
            if (used || side[k] + x > target) continue;
            side[k] += x;
            if (fillSides(a, i - 1, side, target)) return true;
            side[k] -= x;
            if (side[k] == 0) break;
        }
        return false;
    }
    public boolean makesquare(int[] matchsticks) {
        int sum = 0;
        for (int x : matchsticks)
            sum += x;
        if (sum % 4 != 0) return false;
        Arrays.sort(matchsticks);
        return fillSides(matchsticks, matchsticks.length - 1, new int[4], sum / 4);
    }
}
