class Solution {
public:
    string numberToWords(int num) {
        if (!num) return "Zero";
        const string small[] = {"",        "One",     "Two",       "Three",    "Four",
                                "Five",    "Six",     "Seven",     "Eight",    "Nine",
                                "Ten",     "Eleven",  "Twelve",    "Thirteen", "Fourteen",
                                "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen"},
                     tens[] = {"",      "",      "Twenty",  "Thirty", "Forty",
                               "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"},
                     scale[] = {"", "Thousand", "Million", "Billion"};
        string out;
        auto add = [&](const string& s) {
            if (s.empty()) return;
            if (!out.empty()) out += ' ';
            out += s;
        };
        for (int u = 3, d = 1000000000; d; d /= 1000, u--) {
            int v = num / d % 1000;
            if (!v) continue;
            if (v >= 100) {
                add(small[v / 100]);
                add("Hundred");
                v %= 100;
            }
            if (v >= 20) {
                add(tens[v / 10]);
                v %= 10;
            }
            add(small[v]);
            add(scale[u]);
        }
        return out;
    }
};
