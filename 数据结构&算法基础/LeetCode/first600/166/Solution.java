class Solution {
    public String fractionToDecimal(int numerator, int denominator) {
        if (numerator == 0)
            return "0";
        long a = Math.abs((long) numerator), b = Math.abs((long) denominator);
        StringBuilder out = new StringBuilder();
        if ((numerator < 0) != (denominator < 0))
            out.append('-');
        out.append(a / b);
        a %= b;
        if (a == 0)
            return out.toString();
        out.append('.');
        Map<Long, Integer> pos = new HashMap<>();
        while (a != 0 && !pos.containsKey(a)) {
            pos.put(a, out.length());
            a *= 10;
            out.append(a / b);
            a %= b;
        }
        if (a != 0) {
            out.insert(pos.get(a).intValue(), '(');
            out.append(')');
        }
        return out.toString();
    }
}
