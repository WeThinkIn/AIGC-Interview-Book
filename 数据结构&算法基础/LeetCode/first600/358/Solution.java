class Solution {
    public String rearrangeString(String s, int k) {
        if (k <= 1) return s;
        int[] cnt = new int[26], release = new int[26];
        int n = s.length();
        for (int i = 0; i < n; i++)
            cnt[s.charAt(i) - 'a']++;
        StringBuilder ans = new StringBuilder(n);
        for (int i = 0; i < n; i++) {
            int pick = -1;
            for (int j = 0; j < 26; j++)
                if (cnt[j] > 0 && release[j] <= i && (pick < 0 || cnt[j] > cnt[pick])) pick = j;
            if (pick < 0) return "";
            cnt[pick]--;
            release[pick] = i + k;
            ans.append((char) ('a' + pick));
        }
        return ans.toString();
    }
}
