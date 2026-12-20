class Solution {
    public int evalRPN(String[] tokens) {
        int[] stack = new int[tokens.length];
        int top = 0;
        for (String s : tokens) {
            if (s.length() > 1 || Character.isDigit(s.charAt(0)))
                stack[top++] = Integer.parseInt(s);
            else {
                int b = stack[--top];
                switch (s.charAt(0)) {
                    case '+':
                        stack[top - 1] += b;
                        break;
                    case '-':
                        stack[top - 1] -= b;
                        break;
                    case '*':
                        stack[top - 1] *= b;
                        break;
                    default:
                        stack[top - 1] /= b;
                }
            }
        }
        return stack[0];
    }
}
