class Solution {
    public boolean checkRecord(String s) {
        int absent = 0, late = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == 'A' && ++absent >= 2) return false;
            late = c == 'L' ? late + 1 : 0;
            if (late >= 3) return false;
        }
        return true;
    }
}
