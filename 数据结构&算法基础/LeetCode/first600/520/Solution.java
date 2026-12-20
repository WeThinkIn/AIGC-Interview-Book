class Solution {
    public boolean detectCapitalUse(String word) {
        int upper = 0;
        for (int i = 0; i < word.length(); i++)
            if (word.charAt(i) <= 'Z') upper++;
        return upper == 0 || upper == word.length() || (upper == 1 && word.charAt(0) <= 'Z');
    }
}
