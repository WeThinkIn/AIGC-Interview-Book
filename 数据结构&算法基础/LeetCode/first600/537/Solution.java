class Solution {
    public String complexNumberMultiply(String num1, String num2) {
        int i = num1.indexOf('+'), j = num2.indexOf('+');
        int a = Integer.parseInt(num1.substring(0, i)),
            b = Integer.parseInt(num1.substring(i + 1, num1.length() - 1)),
            c = Integer.parseInt(num2.substring(0, j)),
            d = Integer.parseInt(num2.substring(j + 1, num2.length() - 1));
        return (a * c - b * d) + "+" + (a * d + b * c) + "i";
    }
}
