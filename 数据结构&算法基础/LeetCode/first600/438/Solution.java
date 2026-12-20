class Solution {
    public List<Integer> findAnagrams(String s, String p) {
        List<Integer> ans = new ArrayList<>();
        int[] diff = new int[26];
        int left = p.length();
        for (int i = 0; i < p.length(); i++) diff[p.charAt(i) - 'a']++;
        for (int i = 0; i < s.length(); i++) {
            if (diff[s.charAt(i) - 'a']-- > 0)
                left--;
            if (i >= p.length() && ++diff[s.charAt(i - p.length()) - 'a'] > 0)
                left++;
            if (left == 0)
                ans.add(i + 1 - p.length());
        }
        return ans;
    }
}
