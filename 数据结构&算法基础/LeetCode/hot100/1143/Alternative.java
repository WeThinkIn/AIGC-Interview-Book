class Solution {
    public int longestCommonSubsequence(String text1, String text2) {
        if (text1.length() < text2.length()) {
            String temp = text1;
            text1 = text2;
            text2 = temp;
        }
        int size = (text2.length() + 63) >>> 6;
        long[][] positions = new long[26][size];
        long[] row = new long[size];
        for (int i = 0; i < text2.length(); ++i)
            positions[text2.charAt(i) - 'a'][i >>> 6] |= 1L << (i & 63);
        for (int i = 0; i < text1.length(); ++i) {
            long[] pos = positions[text1.charAt(i) - 'a'];
            long carry = 1, borrow = 0;
            for (int j = 0; j < size; ++j) {
                long before = row[j], x = before | pos[j], y = before << 1 | carry;
                carry = before >>> 63;
                long delta = x - y;
                row[j] = x & ~(delta - borrow);
                borrow = (Long.compareUnsigned(x, y) < 0 || delta == 0 && borrow != 0) ? 1 : 0;
            }
        }
        int answer = 0;
        for (long x : row)
            answer += Long.bitCount(x);
        return answer;
    }
}
