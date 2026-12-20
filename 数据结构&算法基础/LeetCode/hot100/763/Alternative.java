class Solution {
    public List<Integer> partitionLabels(String s) {
        List<Integer> parts = new ArrayList<>();
        int[] last = new int[26];
        int i = 0;
        while (i < s.length()) {
            int start = i, stop = i;
            while (i <= stop) {
                char c = s.charAt(i++);
                if (last[c - 'a'] == 0) last[c - 'a'] = s.lastIndexOf(c) + 1;
                stop = Math.max(stop, last[c - 'a'] - 1);
            }
            parts.add(i - start);
        }
        return parts;
    }
}
