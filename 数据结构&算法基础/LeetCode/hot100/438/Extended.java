class Solution {
    public List<Integer> findAnagrams(String s, String p) {
        int n = s.length(), m = p.length();
        List<Integer> answer = new ArrayList<>();
        if (m > n) return answer;
        int[] target = new int[26], window = new int[26];
        for (int i = 0; i < m; i++) {
            target[p.charAt(i) - 'a']++;
            window[s.charAt(i) - 'a']++;
        }
        boolean match = Arrays.equals(target, window);
        if (match) answer.add(0);
        for (int i = m; i < n; i++) {
            int enter = s.charAt(i) - 'a', leave = s.charAt(i - m) - 'a';
            if (enter != leave) {
                ++window[enter];
                --window[leave];
                match = Arrays.equals(window, target);
            }
            if (match) answer.add(i - m + 1);
        }
        return answer;
    }
}
