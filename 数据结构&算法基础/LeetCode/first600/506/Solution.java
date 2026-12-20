class Solution {
    public String[] findRelativeRanks(int[] score) {
        int n = score.length;
        Integer[] idx = new Integer[n];
        for (int i = 0; i < n; i++)
            idx[i] = i;
        Arrays.sort(idx, (a, b) -> Integer.compare(score[b], score[a]));
        String[] medal = {"Gold Medal", "Silver Medal", "Bronze Medal"}, out = new String[n];
        for (int i = 0; i < n; i++)
            out[idx[i]] = i < 3 ? medal[i] : Integer.toString(i + 1);
        return out;
    }
}
