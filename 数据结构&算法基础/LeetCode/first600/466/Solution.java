class Solution {
    public int getMaxRepetitions(String s1, int n1, String s2, int n2) {
        int m = s2.length(), i = 0, done = 0, pos = 0;
        int[] first = new int[m], blocks = new int[m];
        Arrays.fill(first, -1);
        while (i < n1) {
            if (first[pos] != -1) {
                int period = i - first[pos], gain = done - blocks[pos], cycles = (n1 - i) / period;
                i += period * cycles;
                done += gain * cycles;
                if (i == n1) break;
            } else {
                first[pos] = i;
                blocks[pos] = done;
            }
            for (int j = 0; j < s1.length(); j++)
                if (s1.charAt(j) == s2.charAt(pos) && ++pos == m) {
                    done++;
                    pos = 0;
                }
            i++;
        }
        return done / n2;
    }
}
