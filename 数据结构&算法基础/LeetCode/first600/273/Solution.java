class Solution {
    public String numberToWords(int num) {
        if (num == 0) return "Zero";
        String[] small = {"", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight",
                     "Nine", "Ten", "Eleven", "Twelve", "Thirteen", "Fourteen", "Fifteen",
                     "Sixteen", "Seventeen", "Eighteen", "Nineteen"},
                 tens = {"", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty",
                     "Ninety"},
                 scale = {"", "Thousand", "Million", "Billion"};
        StringJoiner out = new StringJoiner(" ");
        for (int u = 3, d = 1000000000; d > 0; d /= 1000, u--) {
            int v = num / d % 1000;
            if (v == 0) continue;
            if (v >= 100) {
                out.add(small[v / 100]).add("Hundred");
                v %= 100;
            }
            if (v >= 20) {
                out.add(tens[v / 10]);
                v %= 10;
            }
            if (v != 0) out.add(small[v]);
            if (u > 0) out.add(scale[u]);
        }
        return out.toString();
    }
}
