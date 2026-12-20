class Solution {
    public List<Integer> findAnagrams(String s, String p) {
        int n = s.length(), m = p.length();
        List<Integer> answer = new ArrayList<>();
        int[] left = new int[26];
        for (int i = 0; i < m; i++)
            left[p.charAt(i) - 'a']++;
        int start = 0;
        for (int i = 0; i < n; i++) {
            int c = s.charAt(i) - 'a';
            left[c]--;
            while (left[c] < 0)
                left[s.charAt(start++) - 'a']++;
            if (i - start + 1 == m) answer.add(start);
        }
        return answer;
    }
}
