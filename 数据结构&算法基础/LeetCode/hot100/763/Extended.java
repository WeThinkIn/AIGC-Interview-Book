class Solution {
    public List<Integer> partitionLabels(String s) {
        int n = s.length();
        int[] end = new int[26];
        int distinct = 0;
        for (int i = n - 1; i >= 0 && distinct < 26; i--) {
            int c = s.charAt(i) - 'a';
            if (end[c] == 0) {
                ++distinct;
                end[c] = i + 1;
            }
        }
        List<Integer> result = new ArrayList<>(distinct);
        int left = 0;
        while (left < n) {
            int next = end[s.charAt(left) - 'a'];
            for (int i = left + 1; i < next && next < n; i++)
                next = Math.max(next, end[s.charAt(i) - 'a']);
            result.add(next - left);
            left = next;
        }
        return result;
    }
}
