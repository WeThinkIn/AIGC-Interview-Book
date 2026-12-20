class Solution {
    public List<List<String>> groupAnagrams(String[] strs) {
        Map<String, List<String>> groups = new HashMap<>(strs.length);
        for (String s : strs) {
            char[] seq = s.toCharArray();
            Arrays.sort(seq);
            String key = new String(seq);
            List<String> group = groups.get(key);
            if (group == null) {
                group = new ArrayList<>();
                groups.put(key, group);
            }
            group.add(s);
        }
        return new ArrayList<>(groups.values());
    }
}
