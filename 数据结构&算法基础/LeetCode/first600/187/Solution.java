class Solution {
    public List<String> findRepeatedDnaSequences(String s) {
        List<String> out = new ArrayList<>();
        if (s.length() < 11)
            return out;
        byte[] seen = new byte[1 << 20];
        int key = 0;
        for (int i = 0; i < s.length(); i++) {
            key = ((key << 2) | ((s.charAt(i) >> 1) & 3)) & 0xfffff;
            if (i < 9)
                continue;
            if (seen[key] == 1)
                out.add(s.substring(i - 9, i + 1));
            if (seen[key] < 2)
                seen[key]++;
        }
        return out;
    }
}
