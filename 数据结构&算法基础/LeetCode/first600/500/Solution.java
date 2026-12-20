class Solution {
    public String[] findWords(String[] words) {
        String row = "12210111011122000010020202";
        List<String> ans = new ArrayList<>();
        for (String word : words) {
            char r = row.charAt(Character.toLowerCase(word.charAt(0)) - 'a');
            boolean ok = true;
            for (int i = 1; i < word.length(); i++)
                if (row.charAt(Character.toLowerCase(word.charAt(i)) - 'a') != r) {
                    ok = false;
                    break;
                }
            if (ok) ans.add(word);
        }
        return ans.toArray(new String[0]);
    }
}
