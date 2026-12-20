class Solution {
    public boolean isIsomorphic(String s, String t) {
        int[] a = new int[128], b = new int[128];
        for (int i = 0; i < s.length(); i++) {
            char x = s.charAt(i), y = t.charAt(i);
            if (a[x] != b[y])
                return false;
            a[x] = b[y] = i + 1;
        }
        return true;
    }
}
