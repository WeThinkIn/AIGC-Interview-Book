class Solution {
    public boolean wordPattern(String pattern, String s) {
        int[] pos = new int[26];
        Map<String, Integer> prev = new HashMap<>();
        int start = 0;
        for (int i = 0; i < pattern.length(); i++) {
            if (start >= s.length()) return false;
            int end = s.indexOf(' ', start);
            if (end < 0) end = s.length();
            String word = s.substring(start, end);
            int k = pattern.charAt(i) - 'a';
            if (pos[k] != prev.getOrDefault(word, 0)) return false;
            pos[k] = i + 1;
            prev.put(word, i + 1);
            start = end + 1;
        }
        return start > s.length();
    }
}
