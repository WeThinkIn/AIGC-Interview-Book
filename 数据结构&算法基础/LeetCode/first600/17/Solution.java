class Solution {
    private static final String[] KEYS = {
        "", "", "abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz"};
    private void fill(String digits, int i, char[] buffer, List<String> out) {
        if (i == digits.length()) {
            out.add(new String(buffer));
            return;
        }
        String letters = KEYS[digits.charAt(i) - '0'];
        for (int j = 0; j < letters.length(); j++) {
            buffer[i] = letters.charAt(j);
            fill(digits, i + 1, buffer, out);
        }
    }
    public List<String> letterCombinations(String digits) {
        List<String> out = new ArrayList<>();
        if (!digits.isEmpty())
            fill(digits, 0, new char[digits.length()], out);
        return out;
    }
}
