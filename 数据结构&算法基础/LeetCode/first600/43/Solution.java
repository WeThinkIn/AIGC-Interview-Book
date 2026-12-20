class Solution {
    public String multiply(String num1, String num2) {
        if (num1.equals("0") || num2.equals("0"))
            return "0";
        int m = num1.length(), n = num2.length();
        int[] digits = new int[m + n];
        for (int i = m - 1; i >= 0; i--)
            for (int j = n - 1; j >= 0; j--) {
                int p = i + j + 1;
                int v = (num1.charAt(i) - '0') * (num2.charAt(j) - '0') + digits[p];
                digits[p] = v % 10;
                digits[p - 1] += v / 10;
            }
        StringBuilder out = new StringBuilder(m + n);
        for (int i = digits[0] == 0 ? 1 : 0; i < m + n; i++) out.append(digits[i]);
        return out.toString();
    }
}
