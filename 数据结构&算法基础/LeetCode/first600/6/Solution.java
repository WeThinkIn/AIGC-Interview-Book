class Solution {
    public String convert(String s, int numRows) {
        if (numRows == 1 || numRows >= s.length())
            return s;
        int step = numRows * 2 - 2;
        StringBuilder out = new StringBuilder(s.length());
        for (int r = 0; r < numRows; r++)
            for (int i = r; i < s.length(); i += step) {
                out.append(s.charAt(i));
                int j = i + step - 2 * r;
                if (r > 0 && r + 1 < numRows && j < s.length())
                    out.append(s.charAt(j));
            }
        return out.toString();
    }
}
