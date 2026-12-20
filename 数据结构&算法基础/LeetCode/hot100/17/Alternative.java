class Solution {
    public List<String> letterCombinations(String digits) {
        if (digits.isEmpty()) return new ArrayList<>();
        String[] keys = {"", "", "abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz"};
        int count = 1, n = digits.length();
        for (int i = 0; i < n; i++)
            count *= keys[digits.charAt(i) - '0'].length();
        List<String> result = new ArrayList<>(count);
        char[] value = new char[n];
        for (int code = 0; code < count; code++) {
            int x = code;
            for (int i = n - 1; i >= 0; --i) {
                String options = keys[digits.charAt(i) - '0'];
                value[i] = options.charAt(x % options.length());
                x /= options.length();
            }
            result.add(new String(value));
        }
        return result;
    }
}
