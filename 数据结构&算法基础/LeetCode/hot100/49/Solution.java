class Solution {
    public List<List<String>> groupAnagrams(String[] strs) {
        Map<String, List<String>> groups = new HashMap<>();
        for (String w : strs) {
            char[] freq = new char[26];
            for (int i = 0; i < w.length(); i++) freq[w.charAt(i) - 'a']++;
            String key = new String(freq);
            groups.computeIfAbsent(key, k -> new ArrayList<>()).add(w);
        }
        return new ArrayList<>(groups.values());
    }
}
