class Solution {
    public String removeDuplicateLetters(String s) {
        int[] rem = new int[26];
        boolean[] seen = new boolean[26];
        char[] stack = new char[26];
        int k = 0;
        for (int i = 0; i < s.length(); i++)
            rem[s.charAt(i) - 'a']++;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            rem[c - 'a']--;
            if (seen[c - 'a']) continue;
            while (k > 0 && stack[k - 1] > c && rem[stack[k - 1] - 'a'] > 0)
                seen[stack[--k] - 'a'] = false;
            stack[k++] = c;
            seen[c - 'a'] = true;
        }
        return new String(stack, 0, k);
    }
}
