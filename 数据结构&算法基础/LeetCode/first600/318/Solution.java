class Solution {
    public int maxProduct(String[] words) {
        int best = 0;
        int[] masks = new int[words.length];
        for (int i = 0; i < words.length; i++) {
            String s = words[i];
            for (int k = 0; k < s.length(); k++)
                masks[i] |= 1 << (s.charAt(k) - 'a');
            for (int j = 0; j < i; j++)
                if ((masks[i] & masks[j]) == 0)
                    best = Math.max(best, s.length() * words[j].length());
        }
        return best;
    }
}
