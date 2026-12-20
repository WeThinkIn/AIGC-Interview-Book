class Solution {
    int value(char c) {
        switch (c) {
            case 'I':
                return 1;
            case 'V':
                return 5;
            case 'X':
                return 10;
            case 'L':
                return 50;
            case 'C':
                return 100;
            case 'D':
                return 500;
            default:
                return 1000;
        }
    }
    public int romanToInt(String s) {
        int last = 0, total = 0;
        for (int i = s.length() - 1; i >= 0; i--) {
            int x = value(s.charAt(i));
            total += x < last ? -x : x;
            last = x;
        }
        return total;
    }
}
