class Solution {
    public String originalDigits(String s) {
        int[] f = new int[128], d = new int[10];
        for (int i = 0; i < s.length(); i++)
            f[s.charAt(i)]++;
        d[0] = f['z'];
        d[2] = f['w'];
        d[4] = f['u'];
        d[6] = f['x'];
        d[8] = f['g'];
        d[3] = f['h'] - d[8];
        d[5] = f['f'] - d[4];
        d[7] = f['s'] - d[6];
        d[1] = f['o'] - d[0] - d[2] - d[4];
        d[9] = f['i'] - d[5] - d[6] - d[8];
        StringBuilder out = new StringBuilder();
        for (int i = 0; i < 10; i++)
            for (int j = 0; j < d[i]; j++)
                out.append((char) ('0' + i));
        return out.toString();
    }
}
