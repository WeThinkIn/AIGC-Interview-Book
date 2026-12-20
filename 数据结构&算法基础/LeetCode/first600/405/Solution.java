class Solution {
    public String toHex(int num) {
        char[] out = new char[8];
        int i = 8;
        do {
            out[--i] = "0123456789abcdef".charAt(num & 15);
            num >>>= 4;
        } while (num != 0);
        return new String(out, i, 8 - i);
    }
}
