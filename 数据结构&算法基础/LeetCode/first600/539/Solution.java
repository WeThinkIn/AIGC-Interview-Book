class Solution {
    public int findMinDifference(List<String> timePoints) {
        if (timePoints.size() > 1440) return 0;
        boolean[] seen = new boolean[1440];
        for (String s : timePoints) {
            int t = ((s.charAt(0) - '0') * 10 + s.charAt(1) - '0') * 60 + (s.charAt(3) - '0') * 10
                + s.charAt(4) - '0';
            if (seen[t]) return 0;
            seen[t] = true;
        }
        int first = -1, prev = -1, best = 1440;
        for (int t = 0; t < 1440; t++)
            if (seen[t]) {
                if (prev < 0)
                    first = t;
                else
                    best = Math.min(best, t - prev);
                prev = t;
            }
        return Math.min(best, first + 1440 - prev);
    }
}
