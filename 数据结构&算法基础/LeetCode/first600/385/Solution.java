class Solution {
    public NestedInteger deserialize(String s) {
        if (s.charAt(0) != '[') return new NestedInteger(Integer.parseInt(s));
        Deque<NestedInteger> st = new ArrayDeque<>();
        for (int i = 0; i < s.length();) {
            char c = s.charAt(i++);
            if (c == '[')
                st.push(new NestedInteger());
            else if (c == ']') {
                NestedInteger val = st.pop();
                if (st.isEmpty()) return val;
                st.peek().add(val);
            } else if (c != ',') {
                int start = i - 1;
                while (i < s.length() && Character.isDigit(s.charAt(i)))
                    i++;
                st.peek().add(new NestedInteger(Integer.parseInt(s, start, i, 10)));
            }
        }
        return new NestedInteger();
    }
}
