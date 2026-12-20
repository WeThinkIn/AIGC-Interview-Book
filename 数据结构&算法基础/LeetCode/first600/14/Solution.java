class Solution {
    public String longestCommonPrefix(String[] strs) {
        String s = strs[0];
        int k = s.length();
        for (int i = 1; i < strs.length && k > 0; i++) {
            int j = 0;
            while (j < k && j < strs[i].length() && s.charAt(j) == strs[i].charAt(j)) j++;
            k = j;
        }
        return s.substring(0, k);
    }
}
