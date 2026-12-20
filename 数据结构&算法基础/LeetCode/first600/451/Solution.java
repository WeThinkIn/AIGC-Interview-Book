class Solution {
    public String frequencySort(String s) {
        int[] f = new int[128];
        List<Character> chars = new ArrayList<>();
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (++f[c] == 1) chars.add(c);
        }
        chars.sort((a, b) -> Integer.compare(f[b], f[a]));
        StringBuilder ans = new StringBuilder(s.length());
        for (char c : chars)
            for (int j = 0; j < f[c]; j++)
                ans.append(c);
        return ans.toString();
    }
}
