class Solution {
    public List<List<String>> groupStrings(String[] strings) {
        Map<String, List<String>> groups = new HashMap<>();
        for (String word : strings) {
            char[] k = word.toCharArray();
            for (int i = 0; i < k.length; i++)
                k[i] = (char) ('a' + (k[i] - word.charAt(0) + 26) % 26);
            groups.computeIfAbsent(new String(k), x -> new ArrayList<>()).add(word);
        }
        return new ArrayList<>(groups.values());
    }
}
